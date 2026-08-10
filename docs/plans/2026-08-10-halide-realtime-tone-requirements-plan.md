---
title: "Halide Linux/Vulkan Real-Time Tone Pipeline - Plan"
type: feat
date: 2026-08-10
artifact_contract: ce-unified-plan/v1
artifact_readiness: implementation-ready
product_contract_source: ce-brainstorm
execution: code
research_run: tone-research-20260810
deepened: 2026-08-10
---

# Halide Linux/Vulkan Real-Time Tone Pipeline - Plan

## Goal Capsule

| Field | Contract |
|---|---|
| Objective | Add a Halide 21 AOT tone stage to the Linux/Vulkan product path so extreme global and local tone adjustments remain natural, monotone, color-stable, responsive, and preview/export consistent. |
| Authority | Product Requirements and Acceptance Criteria define behavior. Key Technical Decisions define the implementation mechanism. Implementation Units may not weaken either layer. |
| Execution profile | Deep, characterization-first, fail-closed GPU integration. Preserve the current WGSL path until the Halide path passes every gate. |
| Start condition | Do not begin U1 until the current PixelMaster worktree has been reviewed, verified, committed, pushed on `refactor/region-graph-foundation`, and recorded by commit SHA without RAW files, screenshots, or temporary artifacts. |
| Stop conditions | Stop the Halide rollout if native same-device interop, bounded completion, resource lifecycle, full replacement-path latency, peak memory, image quality, or preview/export parity cannot be proved. Do not substitute a host image roundtrip or relax an acceptance threshold. |
| Tail ownership | The implementation owner runs all Verification Contract gates, removes abandoned candidate code, records the final allowlist decision, and keeps the feature disabled unless the complete release gate is GO. |

---

## Product Contract

### Summary

Implement the full approved Halide Linux/Vulkan tone scope through a versioned native resource boundary, while keeping the existing monolithic WGSL pipeline as the authoritative fallback. The work includes the minimum engine recovery and non-blocking backend status needed to make fallback truthful; it does not expand into a general GPU hot-plug framework, a UI redesign, or another platform backend.

### Problem Frame

PixelMaster currently applies global and local tone inside one large WGSL fragment pass. The current monotone four-zone model preserves color direction, but extreme highlight, shadow, white, black, brightness, contrast, texture, clarity, and dehaze combinations can still produce gray haze, flattened subjects, edge halos, and inconsistent response across photographs.

The product needs a content-adaptive tone model without splitting preview and export into different algorithms. Halide is suitable for expressing edge-aware analysis and a scheduled per-pixel apply stage, but Halide 21 Vulkan is beta software and its released external-buffer wrapper does not provide the metadata required by its own dispatch paths. wgpu 25 also keeps wgpu-owned `VkBuffer` handles private. The product path therefore depends on a pinned runtime patch, externally allocated shared buffers imported into wgpu, explicit synchronization, and a fail-closed release strategy.

The existing final JPEG readback remains part of PixelMaster's display/export path. The no-host-roundtrip rule applies to image data crossing the wgpu/Halide boundary, not to the existing final encoded-frame path.

### Primary User

The primary user is a professional RAW editor who expects:

- extreme tone adjustments to preserve subject volume, black anchors, and local contrast;
- highlight recovery to avoid bright or dark edge halos;
- the same slider values to have a predictable meaning across photographs;
- global and subject/background local tone to share one visual model;
- continuous dragging, compare, undo/redo, and export to remain direct;
- preview and export to use the same effective backend and algorithm revision.

### Key Product Decisions

- **Halide is a product runtime.** (session-settled: user-directed — chosen over a WGSL-only implementation and an offline Halide oracle: the requested product path must execute Halide in real time.) Governs R1-R5, R7, R8, and R10.
- **The first release is Linux/Vulkan only.** (session-settled: user-directed — chosen over simultaneous Vulkan, D3D12, and Metal delivery: one native interop surface must be proven before platform expansion.) Governs R6, R8, R9, and R12.
- **Every tone-parameter update executes the complete Halide apply stage.** (session-settled: user-directed — chosen over a guidance-only runtime: Halide must own the parameter-dependent image result.) Governs R1, R2, R10, and R11.
- **The current WGSL pipeline remains the fallback.** (session-settled: user-directed — chosen over deleting the legacy path in the first release: failures must preserve editing and export.) Governs R7, R9, R10, and R12.
- **Implementation starts from a recoverable remote baseline.** (session-settled: user-directed — chosen over developing directly on the current dirty worktree: completed PixelMaster work and local RAW assets must not be lost or mixed.) Governs R13.

### Requirements

**Stage ownership and image behavior**

- R1. On an enabled Linux/Vulkan session, Halide is the sole owner of the parameter-dependent tone stage represented by the current global and local `apply_tone_after_exposure()` flow; no parameter is applied by both Halide and WGSL.
- R2. Global and subject/background local tone call one Halide core model; local tone may add its mask, local exposure, independent parameters, and composition, but may not define a second curve or color-preservation formula.
- R3. Tone-only operations preserve the neutral axis, monotone gray response, stable hue direction, initialized alpha, and finite bounded values, including the existing `saturation = -100` cross-stage contract.
- R4. The enabled tone path is content-adaptive and must improve extreme shadow, highlight, and combined zone adjustments without repeatable halo, ringing, gray haze, subject flattening, mask leakage, or mip/tile boundaries.
- R5. Analysis, guidance, histograms, pyramids, and caches are source-relative; preview and export derive from the same source analysis and algorithm revision.

**Runtime, delivery, and compatibility**

- R6. Steady-state image handoff between wgpu and Halide remains on one Vulkan physical and logical device without image mapping, CPU image readback, or CPU image re-upload; measured GPU-native copies are allowed.
- R7. Preview and export use the same effective backend, algorithm revision, parameter mapping, color domain, and source analysis; WGSL may replace Halide only through an explicit fallback state.
- R8. Release packages carry fixed Halide AOT objects, one minimal patched runtime, and required notices without a JIT compiler or LLVM runtime.
- R9. Runtime behavior exposes at least `Disabled`, `Probing`, `Ready`, and `Faulted` Halide session states; unsupported capability, AOT failure, unsafe device state, timeout, dispatch failure, validation failure, or device loss must not crash, black-screen, or permanently block export.
- R10. Slider rendering consumes immutable parameter snapshots, may discard intermediate requests, never publishes an older generation after a newer one, and keeps preview/export on one recorded backend epoch.
- R11. Every tone cache has a complete fingerprint over all data that can change its content; parameter-independent analysis survives normal slider updates, while parameter-dependent output never crosses a parameter generation.
- R12. Existing LaMa coverage, subject/background complement, warp, portrait, levels, curves, HSL, color editor, grading, sharpening, denoise, grain, vignette, and output contracts remain isolated from the Halide migration.
- R13. Before U1, review the dirty worktree, exclude unlicensed RAW files and temporary/personal assets, verify the current PixelMaster baseline, commit it, push `refactor/region-graph-foundation`, and record the remote commit SHA without reverting user work.

### Architecture Contract

#### Data Flow

1. The existing wgpu path evaluates source sampling, warp/inpaint/portrait work, global exposure, white balance, calibration, and the values required by the tone boundary.
2. A pre-tone pass writes versioned color and auxiliary resources. GPU-native copies place them in shared padded buffers.
3. The source-relative analysis resource supplies the adaptive guide. The Halide AOT apply stage evaluates the complete global and local tone snapshot.
4. A GPU-native copy materializes the Halide output for a post-tone WGSL pass beginning at Levels.
5. The existing WGSL `ADJUST` pass bypasses the split path when Halide is disabled or faulted.

#### Input Contract

The versioned tone input declares:

- `Rgba16Float`, RGBA channel order, positive strides, 256-byte row-pitch alignment, allocation size, valid extent, tile origin, and full-image dimensions;
- display-encoded sRGB after global exposure, white balance, and calibration, with RGB allowed to exceed the nominal display range only where the stage contract names it;
- authoritative color alpha, which is not overloaded with mask or diagnostic data;
- source, blur, and blur2 luminance values needed by current texture and clarity semantics;
- dehaze dark ratio, source-relative adaptive guide and confidence, subject mask, and LaMa detail eligibility as explicit auxiliary fields;
- global and local tone parameters, local mask mode, local exposure, ambient color, detail scale, source transform, parameter generation, source revision, analysis revision, and backend epoch;
- the current Vulkan usage state, queue-family ownership, readable/writable range, and completion token.

The first tone ABI contains exactly three input image buffers and one output image buffer. A packing change increments the tone ABI and AOT revision, reruns U2's copy floor, and may not increase the steady-state copy count without a new plan decision. The contract may not infer missing semantics from the old 848-byte all-stage uniform or overload a field.

#### Output Contract

The output is a same-extent `Rgba16Float` GPU buffer with authoritative RGBA, source revision, parameter generation, analysis revision, AOT pipeline revision, backend epoch, completion status, and structured error classification. The failed Halide result is never consumed by the post-tone pass.

#### Failure Semantics

- A pre-submit or confirmed-safe allocation/validation failure may rerender the same still-current snapshot through `ADJUST` and fault Halide for the session.
- A timeout, device-sync error, GPU device error, device loss, or unknown post-submit state transfers the complete old Engine ownership graph into a process-lifetime non-dropping quarantine and enters engine recovery. The quarantined graph includes its wgpu Device/Queue, native allocations, imported buffers, Halide context and scratch, callbacks, and submission coordinator; it is never polled, waited, normally dropped, or destroyed after completion becomes unknown.
- Device recovery is bounded to one automatic Engine reconstruction per session. A successful reconstruction restores WGSL only for the session. The original graph remains intentionally leaked for OS/driver reclamation at process exit, and the 512 MiB incremental recovery cap includes coexistence of that graph with the rebuilt WGSL Engine. If the rebuilt WGSL Engine later reaches another unknown-completion failure, `Unusable` consumes that second graph into a separate non-dropping hold; no third Engine is constructed, and neither graph is polled, waited, dropped, or destroyed before process exit.
- Analysis must become ready before a Halide frame is published. Failure atomically faults to WGSL; the UI may not silently alternate temporary WGSL and Halide frames.
- A session in `Faulted` does not retry Halide per frame. A healthy-device fault may recover only through an explicit re-probe; an unsafe-device fault requires reconstruction or a new session.

### Acceptance Examples

- AE1. **Ready slider drag.** Given a supported Linux/Vulkan session with ready source analysis, when the user drags multiple tone sliders, then every published frame matches the newest source revision, parameter generation, analysis revision, and backend epoch. Covers R1, R2, R6, R10, and R11.
- AE2. **Unsupported backend.** Given a feature-enabled build on a non-Vulkan or non-allowlisted adapter, when a photo opens, then the session records WGSL as the effective backend and preview/export remain available. Covers R7, R8, and R9.
- AE3. **Safe Halide failure.** Given a completed pre-submit failure with a healthy wgpu device, when the current snapshot is still current, then that snapshot is rerendered once through `ADJUST`, the Halide session becomes `Faulted`, and no failed Halide pixels are published. Covers R7, R9, and R10.
- AE4. **Unsafe device failure.** Given a dispatch timeout or device loss, when recovery starts, then the complete old Engine ownership graph is transferred into the process-lifetime non-dropping quarantine, one Engine reconstruction restores WGSL state, stale generations are rejected, and no old queue or in-flight resource is polled, dropped, destroyed, freed, or reused. Covers R6, R9, R10, and R12.
- AE5. **Full-resolution export.** Given a Halide preview for a 4688x7028 RAW, when the user exports, then tiled export uses the same backend epoch, source analysis, parameter mapping, and algorithm revision without seams or exceeding the memory cap. Covers R5, R7, R10, and R11.
- AE6. **Local/background complement.** Given the same tone values on subject and background masks, when each path renders, then both use one core formula and differ only by mask/exposure/composition, with no effect inside protected LaMa coverage. Covers R2, R3, R4, and R12.

### Acceptance Criteria

#### Functional and Invariant Gates

- The R13-recorded executable-reported GPU characterization baseline, currently 131 items, passes in WGSL mode. Halide mode passes the applicable same tests plus the new interop and tone invariants.
- Any intentional baseline change includes old/new evidence, measured deltas, rationale, and explicit review approval. The split path does not authorize bulk golden replacement by itself.
- All 16 endpoint combinations for the four zone controls remain monotone at +/-100, finite, and free of abnormal endpoint pile-up.
- Global and local tone produce the same formula and direction under synthetic masks.
- Neutral axis, skin hue direction, `saturation = -100`, LaMa coverage, subject/background complement, dehaze edges, and the downstream Levels/HSL/curve input contract pass pixel characterization.
- Backend changes invalidate histogram and curve/levels underlays so stale auxiliaries are not displayed.

#### Visual Quality Gate

The licensed manifested RAW corpus contains at least:

- 6 high-contrast indoor portraits with windows or practical lights;
- 4 backlit or mixed-light skin scenes;
- 4 skies, branches, buildings, or other hard highlight edges;
- 4 low-key scenes or dark garments;
- 4 high-saturation, neon, or stage-light scenes;
- 2 haze or low-contrast landscapes;
- 3 camera vendors in total.

Blind review compares the WGSL baseline and the candidate Halide model under default, moderate, extreme, local-subject, local-background, and combined adjustments. At least 80% of extreme cases must be judged more natural or materially less artifact-prone. Moderate adjustments with absolute values at or below 25 may not introduce a repeatable regression category. A repeatable halo, skin hue shift, flattened subject, local leakage, tile seam, or preview/export mismatch is a release blocker regardless of the aggregate preference score.

The final blind panel contains at least three reviewers with professional RAW-editing experience. Reviewers receive randomized pairs and a written rubric with anchor examples for naturalness, halo/ringing, gray haze, subject flattening, skin hue shift, local leakage, and tile/scale artifacts. The report records every reviewer's per-scenario answer, confidence, optional note, aggregate preference, and inter-rater agreement; disagreement is not collapsed to one untraceable consensus score.

Before U6/U7, Gate G2A runs a cheaper directional review after U5 on at least 12 representative blinded pairs with the same rubric and at least three qualified reviewers. G2A requires no blocker artifact and at least two of three reviewers to prefer Halide on at least 60% of the extreme pairs. Failure returns the work to U4/U5 without weakening final thresholds.

#### Performance and Memory Gate

The benchmark record identifies GPU model, VRAM, driver, Vulkan version, desktop session, compositor, power state, display/DPI configuration, Halide/AOT/runtime hashes, tone ABI, algorithm revision, source revision, and build profile. Preview benchmarking warms 30 frames, then sends 500 deterministic seeded parameter updates at 16 ms cadence while curve/levels underlays remain enabled. First-source analysis, backend transitions, cold extent changes, injected failures, delayed host callbacks, suspend/resume, and compositor/video/GPU contention are reported separately from steady-state percentiles.

The first-release eligibility envelope is fixed before a session publishes its first image: Linux/Vulkan sources must be at most 100 megapixels with neither dimension above 16,384 pixels. Halide eligibility also requires that the source aspect's derived current-UI maximum preview (`targetBackingW <= 4,096`) remain at or below 25,165,824 pixels; this adds no UI resize rule and is decided once per source before publication. A source outside either source or derived-preview envelope selects WGSL for the full session, so zoom never silently changes the effective backend. Every allowlisted vendor/driver/capability tuple must pass correctness at the entire envelope, replacement-path latency at both 512x768 and the largest eligible preview extent produced by the current UI, and export memory/latency at the largest supported source or a validated synthetic tile plan plus the largest licensed live source.

On the reference Linux/NVIDIA/Vulkan machine at 512x768 and at the declared maximum preview extent:

- the complete Engine replacement path from immutable tone snapshot through post-tone completion has p95 at or below 16.7 ms and p99 at or below 33 ms;
- the U2 identity handoff floor for three inbound copies, one outbound copy, transitions, and completion has p95 at or below 5 ms and p99 at or below 10 ms;
- all preview interop waits share one 50 ms monotonic deadline after warmup; exceeding it is an unsafe timeout rather than another blocking wait;
- selection-lock wait has p95 at or below 5 ms during the contention benchmark;
- end-to-end UI publication is measured from frontend snapshot scheduling through generation/epoch-checked canvas draw, including lock wait, JPEG encode, and IPC; three consecutive publications or more than 1% of publications above 50 ms fail the gate;
- pre-tone pass, transitions, each copy, Halide GPU kernels, fence wait, post-tone pass, selection-lock delay, encode/IPC, and publication are separately measurable;
- image handoff introduces no host image map, readback, or re-upload.

The source-analysis candidate uses a fixed guide with maximum dimension at or below 1024. After AOT/kernel warmup, analysis build p95 is at or below 300 ms and the attributable first-Halide-frame delay is at or below 350 ms on the reference RAW corpus.

For `example-arw/DSC08947.ARW` at 4688x7028:

- default, four-zone endpoints, and combined extreme exports complete without OOM, panic, device loss, or watchdog timeout;
- each export tile uses one bounded handshake with a 5 s watchdog; batching is a later optimization that requires renewed synchronization proof;
- full export p95 is no more than 1.5 times the committed WGSL release baseline;
- the Halide path adds no more than 512 MiB peak GPU memory and succeeds on an 8 GiB GPU;
- no whole-image Halide input/output allocation is used;
- the recorded normal-operation ledger satisfies `64 * padded_tile_pixels + Halide scratch peak + source analysis + runtime objects + normal retirement reserve <= 512 MiB`, where 64 bytes per padded pixel covers three input and one output shared buffers plus their four `Rgba16Float` staging textures;
- the recorded recovery ledger satisfies `quarantined old Engine graph + rebuilt WGSL Engine - committed WGSL baseline Engine <= 512 MiB`; U7 must reduce the pre-fault pool/tile cap until one full allowed quarantine fits, and no new Halide allocation is permitted after quarantine;
- halo equals the maximum full-resolution support radius of the selected analysis/apply boundary. A pointwise apply may record zero halo; any neighbor sampling requires overlapped input and cropped destination writes.

#### Reliability Gate

- 500 deterministic legal tone updates complete without crash, deadlock, device loss, publication inversion, double free, validation-layer error, or a rising resource trend.
- 50 photo open/close cycles across ready and fallback paths show no stale source or cross-photo cache pollution.
- Bridge allocation bytes, active external regions, pooled buffers/textures, Halide scratch, and deferred-retirement bytes are sampled after warmup and after every photo cycle. Active allocations return to the warm baseline; reserved bytes remain within 1 MiB of the established pool high-water mark; the final 40-cycle reserved-byte slope is non-positive.
- Capability failure, AOT load failure, pre-submit failure, post-submit timeout, output health failure, and device loss each follow the defined failure class.
- A two-stage maximum-pool fault injection forces unknown completion in the Halide Engine, transfers that complete graph into the non-dropping quarantine, reconstructs WGSL once, then forces unknown completion in the rebuilt Engine and transfers it into `UnusableEngineHold`. It records retained CPU/GPU bytes, constructs no third Engine, and proves no Queue/Device/buffer/Halide destructor, poll, or wait executes for either graph; the already-counted two-graph recovery state remains within the 512 MiB incremental cap.
- The allowlist workload matrix includes compositor/video/GPU contention, cold preview extents, delayed completion callbacks, power-state changes, and suspend/resume. Native fence state and delayed host-callback delivery are reported separately; any tuple that produces a benign-looking 50 ms breach remains WGSL-only.
- Release logging stays quiet unless `PM_PERF_LOG=1` or an explicit diagnostic mode is enabled.

#### Release Gate

- The Halide feature is initially disabled by default.
- Only an exact vendor/driver/capability allowlist that passed the complete matrix may be enabled. NVIDIA reference success does not imply AMD or Intel support.
- Unknown devices and non-Linux/non-Vulkan targets use WGSL.
- A missing proof for same-device handoff, bounded completion, parity, latency, memory, lifecycle, or visual quality is NO-GO.

### Success Signals

- High-contrast RAW edits retain black anchors, subject volume, and edge integrity under extreme adjustments.
- The G2A and final qualified RAW-editor panels report that the candidate would require fewer corrective curve/HSL edits after highlight and shadow recovery; the recorded per-scenario question is the measurement owner for this qualitative product signal.
- One slider value remains perceptually predictable across low-key, high-key, and high-dynamic-range photographs.
- Every runtime, driver, schedule, and algorithm revision carries a reproducible benchmark, visual comparison, cache fingerprint, and fallback result.
- Unsupported or faulted devices retain the existing editing and export behavior without increasing black-screen or support risk.

### Scope Boundaries

#### In Scope

- Halide 21 AOT generators and one minimal patched Vulkan runtime for Linux.
- Same-device native-buffer interop, synchronization, ownership, bounded completion, and lifecycle proof.
- Pre-tone/product-tone/post-tone split while preserving monolithic `ADJUST` as fallback.
- Complete global/local tone ownership, source-relative adaptive analysis, caches, tiled export, state, recovery, observability, benchmarks, corpus review, and release gates.
- A compact non-blocking fallback status surface and diagnostics event.

#### Deferred to Follow-Up Work

- AMD and Intel default-enable decisions after independent vendor/driver matrices.
- Replacing the patched runtime with a future upstream Halide release after equivalence and regression proof.
- More advanced GPU overlap or semaphore integration after the synchronous bounded protocol passes product gates.
- Strict source-linear white-balance eyedropper sampling.

#### Out of Scope

- Adobe or Lightroom formula/pixel compatibility claims.
- RAW highlight reconstruction, AI denoise, or model replacement.
- A settings panel or broader editor UI redesign.
- Moving Levels, curves, HSL, color editor, grading, calibration, sharpening, denoise, grain, vignette, or final output into Halide.
- D3D12, Metal, WebGPU, mobile, or a general GPU hot-plug framework.
- CPU image handoff as a product fallback.
- Removing the WGSL tone path in the first release.
- Reordering U5/U6 work in `docs/plans/2026-08-07-001-refactor-region-graph-foundation-plan.md` or automatically starting that plan's U6.

### Dependencies and Assumptions

- Halide upstream tag `v21.0.0`, the exact pinned runtime patch commits, C++17, Vulkan headers/loader, and a supported AOT build toolchain are available.
- wgpu and wgpu-hal are pinned to one exact 25.0.2 crate instance for native interop.
- The reference device supports every generated AOT target feature, including the chosen 16-bit storage/float requirements.
- A licensed manifested 12-image, three-vendor subset is available before G0A, and the complete licensed multi-vendor RAW corpus is available before release approval. `example-arw/DSC08947.ARW` remains a local development golden, not the sole CI corpus.
- Small scalar parameter uploads and an out-of-band diagnostic status word are permitted. Image pixels never cross the host at the wgpu/Halide boundary.
- The current RAW, as-shot white balance, display-sRGB tone-domain, 848-byte WGSL uniform ABI, UI parameter ranges, reset, undo/redo, and project persistence contracts remain unchanged.

### Product Contract Preservation

Restructured, no scope change: R1-R12 retain their approved meaning and IDs; the approved Development Safety Precondition is promoted to R13. The prior Approach, Goal, Scope, Architecture Contract, Acceptance Criteria, Success Signals, Dependencies, Risks, Alternatives, Assumptions, Open Questions, Rollout Gates, References, and Approval Record are consolidated into the unified Product Contract and Planning Contract. Every prior open technical question is now owned by a KTD, an implementation unit, or a fail-closed verification gate.

---

## Planning Contract

### Key Technical Decisions

- KTD1. **Ship a pinned Halide 21 patchset and exact native crate surface.** The engine declares direct, feature-gated wgpu-hal 25.0.2 Vulkan access alongside wgpu 25.0.2. The AOT manifest records `v21.0.0`, an allocator-export backport derived from upstream PR #8871 work not present in the shipped v21 source, the open PR #9110-derived external-buffer-region commit, the bounded-dispatch patch, generator/schedule revision, target features, generated object hashes, and minimal-runtime hash. A repository-owned hermetic OCI build image pins the base-image digest, compiler, linker, CMake, Ninja, sysroot, and archive tools; timestamps, archive order, and build paths are normalized before a clean second-environment byte-identity check. Floating PR heads, transitive-only wgpu-hal access, system-default Halide builds, and host-dependent AOT bytes are rejected. Covers R6 and R8.
- KTD2. **Use one borrowed Vulkan context and one submission coordinator.** (session-settled: user-directed — chosen over a second Halide device and host transfer: the product requires one GPU-resident logical device.) `Engine` retains the wgpu Instance/Adapter/Device/Queue handles, while one coordinator serializes every wgpu queue write/submit/poll that can overlap an active or pending native Halide interop lease. `as_hal` callbacks only copy borrowed handles; they never execute Halide or re-enter mutating wgpu APIs. WGSL-only steady state keeps its current direct path when no interop lease can overlap; this bounds fallback-path churn while preventing uncoordinated queue entry during interop. Covers R6, R9, and R10.
- KTD3. **Use externally allocated, preinitialized shared buffers with an explicit ownership ledger.** The native bridge creates and binds `VkBuffer` and `VkDeviceMemory` on the borrowed wgpu device with the required transfer usage, clears the entire allocation including row padding and unused pooled capacity, and completes that initialization before `Device::create_buffer_from_hal`. wgpu then imports the initialized buffer and owns `VkBuffer` destruction; the bridge owns backing memory; Halide owns only external-region metadata. Normal teardown stops new submissions, drains in-flight Engine borrows, detaches Halide metadata, releases Halide-owned runtime resources, destroys/drops wgpu buffers, polls until deferred destruction retires, then frees memory. Unsafe-device teardown consumes the complete old Engine graph into a process-lifetime non-dropping quarantine instead of guessing completion; normal Drop is never re-enabled after unknown completion. Covers R6 and R9.
- KTD4. **Use one bounded same-queue deadline.** The bring-up protocol may use an explicit double-idle reference, but release uses tracker-compatible transitions, bounded wgpu completion, a fence-backed Halide wait, and a bounded post-Halide transition. All preview waits consume one 50 ms monotonic deadline after warmup; export uses one 5 s watchdog per tile. Timeout or unknown post-submit state is an unsafe-device failure. Native fence state is measured separately from host callback delivery, and an allowlist tuple must survive compositor/video/GPU contention, power transitions, cold extents, and suspend/resume without a false unsafe classification. Exact Vulkan masks and wgpu v25 imported-buffer behavior are proved with synchronization validation in U2. Covers R6, R9, and R10.
- KTD5. **Preserve `ADJUST`; split only the product path.** (session-settled: user-directed — chosen over replacing the only working tone path: WGSL must remain a recoverable fallback.) The pre-tone pass ends after global exposure, white balance, and calibration. Halide owns dehaze, four-zone tone, brightness, contrast, texture, clarity, vibrance, saturation, local exposure, local tone, and masked composition. The post-tone pass begins at Levels and retains all source/mip inputs needed by downstream sharpening and color stages. Covers R1-R3, R7, and R12.
- KTD6. **Materialize a fixed four-buffer tone ABI.** The first contract uses exactly three padded `Rgba16Float` inputs—color, detail guide, and mask/analysis—and one padded `Rgba16Float` output. Color alpha remains authoritative. Auxiliary fields include source/blur/blur2 luminance, detail eligibility, dehaze ratio, subject mask, adaptive base/confidence, and all coordinate/generation metadata. Any packing or copy-count change increments the tone ABI and AOT revision and reruns U2; the existing 848-byte WGSL uniform remains stable. Covers R1-R3, R6, and R12.
- KTD7. **Keep source analysis algorithm-neutral until evidence selects one model.** A fixed-source guide with maximum dimension at or below 1024 yields adaptive base and confidence resources. Bilateral grid, local Laplacian, and a bounded guided decomposition may be characterized, but U4 retains exactly one product model that meets visual, parity, 300 ms analysis p95, memory, and timing gates. Rejected candidates remain research evidence, not runtime paths. Covers R4, R5, and R11.
- KTD8. **Cache only parameter-independent source analysis.** The cache fingerprint includes source identity, decoder revision, dimensions, encoding, analysis and AOT revisions, target capability, mip/tile contract, and every actual source-stage input. It is biased toward over-invalidation and reuses the existing source-generation pattern. Per-parameter Halide output is never cached. Covers R5 and R11.
- KTD9. **Tile preview and full-resolution work through an engine-lifetime resource pool.** A 512x768 preview normally uses one tile; larger eligible previews and every export use one or more tiles sized by the closed normal/recovery ledgers. Each tile reuses padded color/detail/mask/output buffers, four staging textures, and Halide scratch. Pre-tone, Halide apply, and post-tone execute per tile in full-image coordinates; all tiles for one immutable snapshot finish before the existing final target is published, so no intermediate tile becomes visible and no extra full-preview `Rgba16Float` composition image is allocated. The planner closes both the normal-operation ledger and the original-quarantine-plus-rebuilt-WGSL recovery ledger under 512 MiB, reducing the pre-fault tile/pool cap when needed. Halo is the selected model's maximum full-resolution support radius; pointwise apply records zero, while neighbor sampling uses overlap and cropped writes. Covers R5-R7, R9-R11.
- KTD10. **Separate engine health, Halide session state, and source-analysis state.** Engine health is `Healthy`, `Recovering`, or `Unusable`; Halide session state is `Disabled`, `Probing`, `Ready`, or `Faulted`; source analysis is `Missing`, `Analyzing`, `Ready`, or `Failed`. The effective backend and backend epoch derive from these axes. A healthy-device fault may use explicit Halide re-probe; device loss gets one reconstruction and returns as WGSL-only. Covers R7, R9, and R12.
- KTD11. **Make fallback generation-safe and observable.** Every render snapshot carries source revision, parameter generation, analysis revision, and backend epoch. A failed Halide result is discarded. A safe fallback rerenders only if the snapshot remains current; otherwise the newest WGSL snapshot wins. Backend epoch changes emit a diagnostic event, update a compact non-blocking status indicator, invalidate histograms/underlays, and govern export. Covers R7, R9, and R10.
- KTD12. **Gate deployment at build time and runtime.** (session-settled: user-directed — chosen over first-milestone multi-platform delivery: Linux/Vulkan must be proven independently.) `halide-tone` is an opt-in Cargo/Tauri feature. Feature-off and unsupported-device builds compile and run without Halide artifacts. A feature-on build validates the AOT manifest, runtime hashes, Vulkan capability, vendor/driver allowlist, same-device identity, and the declared source/preview envelope before becoming `Ready`. Covers R8 and R9.
- KTD13. **Measure the complete replacement and publication paths.** Instrument submission-coordinator wait, pre-tone pass, transitions, every GPU copy, Halide kernel GPU time, native fence state, host callback delay, post-tone pass, selection-lock delay, encode/IPC, canvas publication, source analysis, export memory, quarantine/recovery memory, and fallback transitions. The standard benchmark warms 30 frames and records 500 seeded updates at 16 ms cadence with underlay contention; the allowlist variant adds compositor/video/GPU contention, cold extents, power-state changes, and suspend/resume. Machine, desktop, driver, runtime, AOT, ABI, and algorithm identities accompany every report. Detailed output is gated by `PM_PERF_LOG=1`; release defaults remain quiet. Covers R9 and R10.

### High-Level Technical Design

#### Product and Fallback Data Flow

```mermaid
flowchart TB
  S[Decoded source and source mips] --> A[Source-relative tone analysis]
  S --> P[WGSL pre-tone pass]
  A --> P
  P --> C1[Color texture to shared buffer]
  P --> C2[Detail texture to shared buffer]
  P --> C3[Mask and analysis texture to shared buffer]
  C1 --> H[Halide AOT tone apply]
  C2 --> H
  C3 --> H
  H --> O[Shared output buffer to tone texture]
  O --> Q[WGSL post-tone pass from Levels]
  Q --> F[Existing target and final readback]
  S --> L[Legacy monolithic ADJUST]
  L --> F
  B{Effective backend} -->|Halide Ready| P
  B -->|Disabled or Faulted| L
```

#### Same-Queue Interop Sequence

```mermaid
sequenceDiagram
  participant R as Render snapshot
  participant C as Submission coordinator
  participant W as wgpu queue
  participant H as Halide runtime
  participant V as Vulkan fence and validation
  R->>C: acquire source/generation/backend epoch
  C->>W: pre-tone pass, GPU copies, imported-buffer transitions
  W-->>C: bounded completion callback
  C->>H: invoke AOT apply on borrowed device and queue
  H->>V: submit with fence
  V-->>H: bounded completion or timeout
  H-->>C: structured status
  alt completed and snapshot current
    C->>W: output transition, copy, post-tone pass
    W-->>R: publish only matching epoch/generation
  else safe Halide fault
    C->>W: rerender current snapshot through ADJUST
  else unsafe device state
    C-->>R: quarantine and request Engine recovery
  end
```

#### Runtime State Axes

```mermaid
stateDiagram-v2
  state EngineHealth {
    [*] --> Healthy
    Healthy --> Recovering: device loss or unsafe timeout
    Recovering --> Healthy: one rebuild succeeds in WGSL-only mode
    Recovering --> Unusable: rebuild fails or second unsafe failure
  }
  state HalideSession {
    [*] --> Disabled
    Disabled --> Probing: feature and platform qualify
    Probing --> Ready: interop and capability pass
    Probing --> Faulted: capability or initialization fails
    Ready --> Faulted: safe Halide failure
    Faulted --> Probing: explicit healthy-device re-probe
    Ready --> Disabled: device rebuild restores WGSL only
    Faulted --> Disabled: device rebuild restores WGSL only
  }
  state SourceAnalysis {
    [*] --> Missing
    Missing --> Analyzing: Ready session loads source
    Analyzing --> Ready: fingerprinted analysis completes
    Analyzing --> Failed: analysis fails
    Ready --> Missing: fingerprint changes
  }
```

#### Gate and Unit Dependency Flow

```mermaid
flowchart TB
  G0{Remote baseline recorded} -->|yes| U1[U1 AOT toolchain, patchset, candidate falsification]
  G0 -->|no| STOP0[Stop before implementation]
  U1 --> G0A{AOT reproducibility and candidate viability GO}
  G0A -->|no| STOPA[Stop before native product integration]
  G0A -->|yes| U2[U2 Native interop proof]
  U2 --> G1{Ownership, sync, bounded wait GO}
  G1 -->|no| STOP1[Feature stays off]
  G1 -->|yes| U3[U3 Split path and tone ABI]
  U3 --> U4[U4 Source analysis and cache]
  U4 --> U5[U5 Full Halide tone apply]
  U5 --> G2{Preview quality and latency GO}
  G2 -->|no| STOP2[Revise candidate without weakening gates]
  G2 -->|yes| G2A{Qualified RAW-editor direction GO}
  G2A -->|no| STOP2A[Return to U4 or U5]
  G2A -->|yes| U6[U6 Fallback, generation, recovery]
  U6 --> U7[U7 Tiled export and parity]
  U7 --> U8[U8 Release matrix and docs]
  U8 --> G3{All release gates GO}
  G3 -->|no| STOP3[Keep disabled]
  G3 -->|yes| ENABLE[Allowlisted Linux Vulkan enablement]
```

### Native Resource Ownership

| Resource | Created by | Runtime use | Destruction authority | Required boundary |
|---|---|---|---|---|
| Vulkan Instance, physical device, logical device, queue | wgpu | Borrowed by Halide custom context | wgpu | Halide context release never destroys borrowed handles. |
| Shared `VkBuffer` | Native bridge on wgpu device | Fully cleared before import, then imported by wgpu and wrapped as an external Halide region | wgpu imported-buffer lifecycle on confirmed-safe completion | The bridge never destroys it directly; padding and unused pooled capacity are initialized before unsafe import. |
| Shared `VkDeviceMemory` | Native bridge | Backs the shared buffer | Native bridge on confirmed-safe completion | Free only after Halide detach, wgpu buffer destruction, deferred retirement, and normal GPU completion. |
| Halide external-region metadata | Patched Halide runtime | Supplies size, offset, stride, crop, and ownership metadata | Halide detach/release on confirmed-safe completion | Never frees caller-owned buffer or memory. |
| Unsafe Engine quarantine/hold | Recovery host | Retains the complete original Engine graph after the first unknown completion and, after a second unsafe failure, the rebuilt WGSL graph | None in process lifetime | Consume and intentionally never Drop/poll/wait; one recovery episode, at most two retained graphs, and no third Engine; OS/driver reclaims at process exit. |
| Halide internal scratch, scalar buffers, descriptors, shaders | Patched Halide runtime allocator | AOT execution | Halide runtime | Release before borrowed wgpu device teardown on a healthy device. |
| Pre/post textures and shared-buffer pool | Engine | Reused across preview and export tiles | Engine/wgpu | Pool key includes padded extent and ABI revision. |
| Source analysis | Halide analysis plus wgpu texture materialization | Sampled by pre-tone pass | Source cache/Engine | Fingerprint governs reuse and invalidation. |

### Failure Classification

| Failure class | Examples | Current frame | Session transition | Recovery |
|---|---|---|---|---|
| Unsupported | Feature absent, non-Linux, non-Vulkan, non-allowlisted adapter | Render through `ADJUST` | Halide `Disabled` | New supported session only. |
| Safe pre-submit | AOT load error, bounds rejection, buffer allocation failure before submit | Rerender current snapshot if still current | Halide `Faulted` | No per-frame retry. |
| Safe completed-output | Fence completed, output health flag failed, queue/device confirmed healthy | Discard Halide output and rerender current snapshot | Halide `Faulted` | New session or explicit healthy-device re-probe; no Engine rebuild is required. |
| Unsafe post-submit | Fence timeout, sync error, unknown completion, GPU device error | Hold the last valid frame; publish no new result | Engine `Recovering`, or `Unusable` after the rebuilt Engine fails | First failure quarantines the original graph and rebuilds once; second failure non-droppingly holds the rebuilt graph and constructs no third Engine. |
| Device lost | wgpu callback reports loss | Hold the last valid frame; publish no new result | Engine `Recovering` | Quarantine if completion/destruction is unsafe; one rebuild and state replay; second failure is `Unusable`. |
| Stale generation | New source, parameter, analysis, or backend epoch supersedes work | Discard result | No health transition | Render latest snapshot. |

### Output Structure

```text
src-tauri/engine/halide/
├── CMakeLists.txt
├── aot-manifest.toml
├── generator/
│   └── tone_generator.cpp
├── runtime/
│   ├── pm_halide_vulkan_bridge.cpp
│   └── pm_halide_vulkan_bridge.h
└── patches/
    ├── 0001-export-vulkan-memory-allocator.patch
    ├── 0002-wrap-external-vkbuffer-as-region.patch
    └── 0003-fence-backed-bounded-dispatch.patch

src-tauri/engine/src/tone/
├── mod.rs
├── contract.rs
├── analysis.rs
├── cache.rs
├── halide.rs
├── state.rs
├── tile.rs
└── vulkan.rs
```

The exact patch filenames may change when the pinned commits are recorded. The manifest and implementation units remain authoritative.

### Sequencing and Proof Direction

- Characterize the committed WGSL baseline before changing the pass boundary.
- Prove AOT reproducibility and falsify obviously unviable adaptive candidates in a disposable non-product harness before committing to native product integration.
- Prove native lifecycle with an identity kernel before changing the production shader.
- Prove the split path with identity tone, then select the final adaptive guide in U4.
- Select one guide model from measured candidates, then implement the complete Halide tone stage.
- Run G2A's qualified RAW-editor directional review before recovery and export work.
- Add fault recovery and tiled export only after the preview path is correct, measurable, and directionally accepted.
- Keep default enablement until the end; a partial implementation remains opt-in and WGSL-first.

### Planning Assumptions

- Capability and identity probing runs once during Engine creation before the first photo becomes interactive. The existing photo-loading surface absorbs any overlap; no transient backend badge is shown, and a bounded probe failure selects WGSL or enters the defined unsafe recovery path before image publication.
- Analysis is completed or atomically failed before the first Halide frame for a source. The existing photo-loading state absorbs this work; there is no temporary backend switch.
- The initial release protocol favors correctness and bounded completion over GPU overlap. Optimization may remove redundant waits only after synchronization validation and equivalent lifecycle proof.
- The runtime patch is a maintained third-party dependency until an upstream Halide release provides equivalent context, external-buffer, and bounded-completion behavior.
- Pure ABI/cache/state tests run under ordinary `cargo test`; live Vulkan behavior stays in `halideprobe`, `selftest`, and `tonecheck` so non-GPU workspace tests remain portable.
- The guide model, exact Vulkan masks, and allowlist are implementation-time measured choices with fixed decision gates below; they are not launch-blocking product questions.

### System-Wide Impact

- **Engine architecture:** `Engine` retains Instance/Adapter ownership, gains pooled split-path resources, a submission coordinator, a tone backend, source analysis, and timing instrumentation.
- **Native build:** the engine gains C++/Halide AOT generation, exact wgpu-hal linkage, runtime patch provenance, feature propagation, and notices.
- **Application state:** the immutable single Engine slot becomes replaceable so device recovery can replay the current source, masks, faces, inpaint assets, warp state, curves, and parameters.
- **Frontend:** backend epoch/status joins the render contract; one compact status indicator, explicit recovering/unusable canvas states, a safe-fault re-probe action, and existing underlay invalidation are added without changing tone controls or adding a settings panel.
- **Testing and release:** selftest, tonecheck, corpus manifests, interop probe, release scripts, and handoff documentation gain feature-on/off and backend comparison coverage.

### Risks and Mitigations

| Risk | Impact | Mitigation and owner |
|---|---|---|
| Patched beta runtime becomes a product fork | High maintenance and upgrade risk | KTD1 pins every source/hash; U1 adds provenance and reproducibility; future upstream replacement remains follow-up work. |
| wgpu defers imported-buffer destruction | Invalid memory free or driver crash | KTD3 normal teardown polls deferred destruction; U2 validates 500 lifecycle cycles; unsafe completion transfers the complete Engine graph to non-dropping quarantine. |
| Raw Halide submit bypasses wgpu relay semaphores | Race, corruption, or deadlock | KTD2-KTD4 require one coordinator, bounded pre-completion, same queue, explicit transitions, and synchronization validation. |
| Bounded timeout cannot cancel GPU work | Unsafe reuse or destructor wait after timeout | KTD3-KTD4 move the complete old Engine graph into a process-lifetime non-dropping quarantine, allow one rebuild, and prohibit old Queue/Device polling or Drop. |
| Recovery quarantine exceeds memory budget | Required fallback doubles retained GPU/process allocations | U2/U7 close a worst-case fault ledger under the same +512 MiB cap, reduce pool/tile caps if needed, and prohibit new Halide allocations after quarantine. |
| Added half-float materialization changes current results | Characterization and visual drift | U3 compares identity split against `ADJUST`; no golden change is accepted without measured review evidence. |
| Multiple input buffers and copies miss 16.7 ms | Product path cannot ship | U2 measures handoff floor; U5 measures complete replacement; any miss keeps the feature off. |
| Candidate guide causes halo or scale drift | Product goal fails | KTD7 and U4 select by corpus, parity, memory, and timing; one repeatable artifact blocks release. |
| Full-image buffers exceed 512 MiB | OOM on 8 GiB GPU | KTD9 mandates a closed 64-byte-per-pixel incremental ledger and one bounded handshake per pooled tile; U7 records seam and memory proof. |
| Synchronous per-tile handshakes exceed 1.5x export p95 | Product export cannot ship | U7 measures this before U8. Failure keeps the feature off; batching requires a new synchronization proof rather than a relaxed gate. |
| Device reconstruction loses session state | User output changes after fallback | U6 centralizes Engine replay under `selection_lock` and tests source/mask/inpaint/warp/curve restoration. |
| Backend transition leaves stale histogram/underlay | UI contradicts canvas | KTD11 increments backend epoch and render revision; U6 tests every derived render channel. |
| Single sample overfits the schedule | Weak cross-camera quality | U8 requires licensed, tagged, multi-vendor corpus and blind review. |
| AOT build introduces LLVM into release | Package size and deployment regression | U1 keeps LLVM build-time-only and verifies release contents. |

### Sources and Research

**Repository patterns**

- `src-tauri/engine/src/shader.rs` — `ADJUST`, `ToneArgs`, `apply_tone_after_exposure()`, dehaze inputs, local mask composition, and downstream stage order.
- `src-tauri/engine/src/lib.rs` — `Engine`, `render_rgba()`, source mips, dehaze cache, 848-byte ABI, final readback, and source generations.
- `src-tauri/src/commands/mod.rs` — serialized preview/export flow, `selection_lock`, persistence, and performance logging.
- `src/hooks/useRenderLoop.ts` — single-flight latest-generation publication and secondary histogram underlay renders.
- `src-tauri/engine/build.rs` and `src-tauri/engine/src/raw.rs` — existing native FFI/bindgen pattern.
- `src-tauri/engine/src/bin/selftest.rs`, `src-tauri/engine/src/bin/tonecheck.rs`, `scripts/verify-release.sh`, and `tests/raw-corpus/README.md` — characterization, visual sweep, corpus, and release gates.

**External implementation guidance**

- Halide v21.0.0 Vulkan documentation: https://github.com/halide/Halide/blob/v21.0.0/doc/Vulkan.md
- Halide v21 Vulkan runtime context: https://github.com/halide/Halide/blob/v21.0.0/src/runtime/HalideRuntimeVulkan.h
- Halide v21 Vulkan runtime implementation: https://github.com/halide/Halide/blob/v21.0.0/src/runtime/vulkan.cpp
- Halide external-buffer region work: https://github.com/halide/Halide/pull/9110
- Halide Vulkan allocator export work: https://github.com/halide/Halide/pull/8871
- Halide local Laplacian reference: https://github.com/halide/Halide/tree/v21.0.0/apps/local_laplacian
- Halide bilateral grid reference: https://github.com/halide/Halide/tree/v21.0.0/apps/bilateral_grid
- wgpu 25.0.2 API: https://docs.rs/wgpu/25.0.2/wgpu/
- wgpu-hal 25.0.2 Vulkan source: https://docs.rs/wgpu-hal/25.0.2/src/wgpu_hal/vulkan/

---

## Implementation Units

### U1. Reproducible Halide AOT Toolchain, Patched Runtime, and Candidate Falsification

**Goal:** Produce a feature-gated, byte-reproducible Halide AOT identity build and minimal patched Vulkan runtime, and falsify unviable adaptive candidates before native product integration, without changing the default WGSL product path.

**Requirements:** R3-R5, R8, R9, R13; KTD1, KTD7, KTD12.

**Dependencies:** R13 start condition, recorded remote baseline SHA, and the licensed manifested 12-image/three-vendor G0A subset.

**Files:**

- `src-tauri/Cargo.toml`
- `src-tauri/Cargo.lock`
- `src-tauri/engine/Cargo.toml`
- `src-tauri/engine/build.rs`
- `src-tauri/engine/halide/CMakeLists.txt`
- `src-tauri/engine/halide/aot-manifest.toml`
- `src-tauri/engine/halide/toolchain/Containerfile`
- `src-tauri/engine/halide/generator/tone_generator.cpp`
- `src-tauri/engine/halide/runtime/pm_halide_vulkan_bridge.cpp`
- `src-tauri/engine/halide/runtime/pm_halide_vulkan_bridge.h`
- `src-tauri/engine/halide/patches/0001-export-vulkan-memory-allocator.patch`
- `src-tauri/engine/halide/patches/0002-wrap-external-vkbuffer-as-region.patch`
- `src-tauri/engine/halide/patches/0003-fence-backed-bounded-dispatch.patch`
- `src-tauri/engine/src/bin/halidecandidate.rs`
- `src-tauri/engine/tests/halide_aot_contract.rs`
- `scripts/build-halide-tone.sh`
- `scripts/verify-halide-aot.sh`
- `scripts/verify-halide-candidate.sh`
- `scripts/verify-release.sh`
- `tests/raw-corpus/README.md`
- `docs/09-换机交接与后续开发指南.md`

**Approach:**

1. Pin Halide, LLVM, Clang, linker, CMake, Ninja, sysroot, archive tools, and the OCI base image by exact version/digest; normalize timestamps, archive order, debug/build paths, and locale/timezone inputs.
2. Record whether each runtime change is a v21-absent upstream backport or open-PR-derived commit, then apply the smallest patch that supplies allocator export, external buffer regions, detach semantics, and bounded dispatch completion.
3. Generate one standalone runtime and `no_runtime` AOT objects through a manifest-driven build inside the pinned toolchain.
4. Make build-time validation reject missing hashes, wrong targets, floating sources, multiple wgpu-hal versions, host-dependent AOT bytes, or a release artifact containing JIT/LLVM.
5. Propagate `halide-tone` through engine and Tauri features while leaving feature-off builds independent of Halide files.
6. Before U2, run a disposable non-product AOT falsification harness over at least 12 licensed, manifested images spanning three vendors. Each candidate executes as the pinned Halide Vulkan AOT object with its proposed Vulkan schedule and target features on the reference GPU/driver; host file decode/upload is allowed only in this disposable harness, and CPU-target timing is not evidence. At least one candidate must preserve R3 invariants, fit the <=1024 guide contract, stay within the projected Vulkan scratch/analysis ledger, meet the 300 ms warmed GPU analysis target, and show no repeatable blocker category. Record GPU/driver, Vulkan target string, object/schedule hash, GPU timing, and peak Vulkan scratch; none of the harness image-transfer path may enter the product.

**Execution note:** Prefer install/build/runtime smoke proof over product integration. U1 ends with identity AOT artifacts and a disposable candidate-viability report, not a selected product model or production tone path.

**Patterns to follow:** `src-tauri/engine/build.rs`, `src-tauri/engine/wrapper.h`, `src-tauri/engine/src/raw.rs`, and existing feature propagation for `custom-protocol`.

**Test scenarios:**

1. A feature-off workspace build on a machine without Halide compiles and uses WGSL.
2. A feature-on build with the exact manifest links one runtime and the expected AOT objects.
3. A changed source tag, patch provenance/commit, generator revision, target feature, or object hash is rejected before link.
4. Halide missing from the feature-on build returns a clear build error; it never silently links a system-default version.
5. Release artifact inspection finds the MIT notice and minimal runtime but no Halide JIT compiler or LLVM runtime.
6. The engine declares direct Vulkan-capable wgpu-hal access and the resolved dependency tree contains one exact wgpu-hal 25.0.2 instance.
7. Two clean environments built from the pinned OCI image regenerate byte-identical AOT/runtime artifacts after normalized paths, timestamps, and archive order.
8. Gate G0A's 12-image disposable report records the reference GPU/driver, Vulkan target string, object/schedule hash, GPU timing, and peak Vulkan scratch and proves that at least one Vulkan AOT candidate meets the invariant, guide-size, scratch-growth, analysis-latency, and blocker-artifact floor. A CPU target or unspecified backend cannot pass G0A.

**Verification:** The same checkout and pinned toolchain regenerate byte-identical AOT artifacts, default builds remain WGSL-only, the generated manifest is sufficient to reproduce the shipped native dependency, and G0A prevents native product integration when no algorithm candidate clears the minimum viability floor.

### U2. Native Vulkan Interop Stop/Go Proof

**Goal:** Prove same-device shared-buffer use, synchronization, bounded completion, and lifecycle safety before any tone algorithm depends on the bridge.

**Requirements:** R6, R8-R10; AE2-AE4; KTD2, KTD3, KTD4, KTD6, KTD12.

**Dependencies:** U1.

**Files:**

- `src-tauri/engine/src/lib.rs`
- `src-tauri/engine/src/tone/mod.rs`
- `src-tauri/engine/src/tone/contract.rs`
- `src-tauri/engine/src/tone/halide.rs`
- `src-tauri/engine/src/tone/tile.rs`
- `src-tauri/engine/src/tone/vulkan.rs`
- `src-tauri/engine/src/bin/halideprobe.rs`
- `src-tauri/engine/src/bin/selftest.rs`
- `src-tauri/engine/halide/runtime/pm_halide_vulkan_bridge.cpp`
- `src-tauri/engine/halide/runtime/pm_halide_vulkan_bridge.h`
- `scripts/verify-halide-interop.sh`

**Approach:**

1. Retain the wgpu Instance and Adapter and extract borrowed Vulkan handles only inside short `as_hal` callbacks.
2. Add one Engine submission coordinator that owns the interop critical section only while an interop lease is active or can overlap; WGSL-only work outside that window keeps the existing direct queue path.
3. Allocate and bind padded external buffers with transfer usage, clear every byte of the allocation including row padding and unused pooled capacity, wait for that initialization to complete, then import them into wgpu, attach Halide external-region metadata, and execute an identity/checksum AOT kernel.
4. Establish explicit tracked states and a bounded wgpu-to-Halide-to-wgpu completion protocol on the same queue, recording native fence completion separately from host callback delivery.
5. Implement confirmed-safe normal teardown and process-lifetime unsafe Engine quarantine paths according to the ownership matrix.
6. Record the handoff timing floor and prove a bounded tile plan for the declared maximum eligible preview. Fail U2 if correctness, initialization, aggregate copy/handshake count, lifecycle, contention tolerance, or recovery memory cannot be proved without host image copies.

**Execution note:** Start with synthetic patterns and validation layers. Do not split the production shader until this gate is GO.

**Patterns to follow:** Engine-owned GPU resources in `src-tauri/engine/src/lib.rs` and the source-generation/cache style used by dehaze.

**Test scenarios:**

1. wgpu writes a padded `Rgba16Float` pattern, Halide transforms it, and wgpu reads/copies the expected result without mapping a shared image buffer.
2. Odd image widths, row padding, non-zero tile origins, pooled reuse after smaller/larger extents, and the maximum preview extent preserve channel and stride semantics. A native pre-import clear initializes the full allocation; poisoned padding/unused-range checks never expose undefined bytes.
3. `as_hal` returns no Vulkan backend or a physical/device/queue mismatch; state becomes disabled/faulted and WGSL remains available.
4. Vulkan synchronization validation reports no missing barrier, queue misuse, or ownership error over 500 create/initialize/import/dispatch/detach/destroy cycles.
5. Normal teardown proves Halide metadata detaches before wgpu buffer destruction and backing memory release.
6. A forced timeout after the maximum pool is resident transfers the complete old Engine graph into a process-lifetime quarantine. Destructor counters prove no old Queue/Device/buffer/Halide Drop, poll, wait, or destroy path executes before process exit; one rebuilt WGSL Engine stays within the recovery ledger.
7. A pre-submit AOT/bounds/allocation/initialization failure leaves the device healthy, imports no partially initialized resource, and classifies as safe fallback.
8. Concurrent preview, underlay, source upload, and curve-LUT writes that can overlap an interop lease cannot enter the raw queue outside the submission coordinator; WGSL-only steady state without an interop lease retains the existing path and characterization.
9. Covers AE2. A feature-on build on a non-Vulkan adapter records WGSL without a crash.
10. Covers AE4. Device loss invalidates all borrowed handles and follows the complete-graph quarantine path when completion is unsafe.
11. The 512x768 identity handoff with exactly three inbound and one outbound copy records p95 at or below 5 ms and p99 at or below 10 ms after warmup.
12. The largest eligible current-UI preview extent uses a closed bounded tile plan; aggregate copy/handshake count, correctness, seam-free coordinates, full-snapshot completion, and recovery memory pass without host image transfer or an extra full-preview `Rgba16Float` image.
13. Contention, power-state, cold-extent, delayed-callback, and suspend/resume injections distinguish native fence state from host callback delay. Any false unsafe timeout makes that exact tuple NO-GO for the allowlist.

**Verification:** Gate 1 is GO only when the probe proves device identity, full-allocation initialization before unsafe import, no host image roundtrip, a three-input/one-output 512x768 handoff floor within 5/10 ms p95/p99, a bounded aggregate tile/copy plan for the declared maximum preview, a shared 50 ms preview deadline under the allowlist workload matrix, tracker-compatible transitions, zero validation errors, deterministic confirmed-safe teardown, process-lifetime unsafe quarantine, a closed recovery ledger, and stable lifecycle counts.

### U3. Split Product Path and Versioned Tone ABI

**Goal:** Materialize pre-tone and post-tone passes plus pooled shared resources while keeping `ADJUST` behaviorally unchanged as fallback.

**Requirements:** R1-R3, R6, R7, R12; KTD5, KTD6, KTD9.

**Dependencies:** U2 GO.

**Files:**

- `src-tauri/engine/src/shader.rs`
- `src-tauri/engine/src/lib.rs`
- `src-tauri/engine/src/tone/contract.rs`
- `src-tauri/engine/src/tone/tile.rs`
- `src-tauri/engine/src/bin/selftest.rs`

**Approach:**

1. Preserve `shader::ADJUST` as the compiled fallback oracle.
2. Factor shared WGSL declarations carefully and add a pre-tone multi-render-target pass that emits color, detail-guide, and mask/analysis textures.
3. Add an identity Halide stage and a post-tone pass beginning at Levels.
4. Define one versioned tone ABI with Rust, C, and Halide bindings for padded extents, channels, ranges, generations, and tile coordinates.
5. Pool pre-tone/post-tone textures and shared buffers by padded tile extent and ABI revision; 512x768 normally uses one tile, while larger previews use the U2-proved planner and write every post-tone tile directly into the existing final target before one generation-level publication.
6. Compare the identity split path against `ADJUST` before allowing any tone behavior change.

**Execution note:** Add characterization before moving behavior. Treat every f32-to-f16 materialization delta as evidence to review, not a reason to rewrite goldens.

**Patterns to follow:** Existing `ADJUST` bind-group construction, 848-byte ABI characterization tests, and `make_pipeline()` conventions in `src-tauri/engine/src/lib.rs`.

**Test scenarios:**

1. Default parameters on synthetic and real RAW inputs keep split-identity pixels within an approved half-float materialization tolerance.
2. Pre-tone color matches the post-global-exposure/WB/calibration display-sRGB contract for gamma and linear sources.
3. Detail buffers reproduce source, blur, and blur2 luminance values and LaMa eligibility at mip boundaries.
4. Subject/background and no-mask cases produce the expected auxiliary masks without changing authoritative alpha.
5. Post-tone Levels, RGB levels, curves, HSL, color editor, grading, sharpening, denoise, grain, and vignette receive the same semantic inputs as `ADJUST`.
6. The existing 848-byte WGSL uniform size and runtime offsets remain unchanged.
7. The split path handles odd widths, minimum extents, maximum eligible previews with multiple tiles, and padded rows without uninitialized output, seams, partial publication, or an extra full-preview `Rgba16Float` composition allocation.
8. The full committed WGSL selftest stays unchanged and passing.
9. The post-tone path still publishes the existing `Rgba8Unorm` `Frame`/JPEG contract; `Rgba16Float` remains internal to the tone boundary.

**Verification:** The identity product path establishes a stable tone boundary, the fallback remains byte/characterization stable, and every consumer on both sides of the split has an explicit field owner.

### U4. Source-Relative Analysis and Cache

**Goal:** Implement and select one source-relative edge-aware analysis model with complete invalidation and a stable preview/export guide contract.

**Requirements:** R4, R5, R11, R12; KTD7, KTD8.

**Dependencies:** U3.

**Files:**

- `src-tauri/engine/halide/generator/tone_generator.cpp`
- `src-tauri/engine/src/lib.rs`
- `src-tauri/engine/src/tone/analysis.rs`
- `src-tauri/engine/src/tone/cache.rs`
- `src-tauri/engine/src/tone/contract.rs`
- `src-tauri/engine/src/bin/halideprobe.rs`
- `src-tauri/engine/src/bin/tonecheck.rs`
- `tests/raw-corpus/README.md`

**Approach:**

1. Define an algorithm-neutral low-resolution output with adaptive base, confidence, and source-coordinate sampling semantics.
2. Characterize bounded bilateral-grid, local-Laplacian, and guided candidates only where each can satisfy the same interface.
3. Select and retain one model using locked halo, source-scale, parity, memory, and analysis-latency evidence.
4. Build analysis once per complete fingerprint and materialize its GPU result for pre-tone-pass sampling.
5. Complete or atomically fail analysis before the source publishes a Halide frame.

**Execution note:** This unit is metric-driven. Keep the winning model and its evidence; remove candidate runtime code that does not win.

**Patterns to follow:** `build_dehaze_map()`, `dehaze_source_mip()`, `source_generation`, `dehaze_generation`, and strict decoder-revision cache tests.

**Test scenarios:**

1. Loading one source builds one analysis; ordinary tone slider changes reuse it.
2. Source identity, decoder revision, dimensions, encoding, analysis revision, AOT revision, device capability, or mip/tile contract changes force rebuild.
3. A new or renamed source cannot reuse stale analysis from another photo.
4. Preview and full-resolution ROI sampling use one source-coordinate guide and remain within the parity threshold.
5. Hard highlight edges, dark garments, skin boundaries, and low-contrast haze do not produce repeatable guide halos or confidence discontinuities.
6. Analysis failure faults atomically to WGSL before a Halide frame is published.
7. Cache memory remains bounded across 50 photo switches and over-invalidation produces only a rebuild, never a wrong image.
8. The retained candidate records its quality, timing, memory, and rejected-alternative evidence in the AOT/algorithm revision.
9. At a fixed guide maximum dimension no greater than 1024, warmed analysis build p95 is at or below 300 ms and attributable first-Halide-frame delay is at or below 350 ms.

**Verification:** Exactly one source-analysis implementation remains in the product path, its fingerprint covers every content input, and source-scale parity is demonstrated on the manifested corpus.

### U5. Complete Halide Tone Apply and Preview Integration

**Goal:** Implement the full parameter-dependent global/local tone model in one fused per-update Halide apply path and meet preview invariants and latency.

**Requirements:** R1-R4, R6, R10, R12; AE1, AE6; KTD5, KTD6, KTD7, KTD8, KTD13.

**Dependencies:** U4.

**Files:**

- `src-tauri/engine/halide/generator/tone_generator.cpp`
- `src-tauri/engine/src/lib.rs`
- `src-tauri/engine/src/tone/contract.rs`
- `src-tauri/engine/src/tone/halide.rs`
- `src-tauri/engine/src/bin/selftest.rs`
- `src-tauri/engine/src/bin/tonecheck.rs`

**Approach:**

1. Port the complete stage ownership from KTD5 into one Halide core function.
2. Apply the core once for global tone and once for local tone with independent parameters, local exposure, mask, and composition.
3. Preserve monotone zone mapping and luma/chroma color direction while using the selected adaptive base to constrain edge-aware response and detail gain.
4. Fuse the per-update apply schedule and execute it through the U2/U3 tile planner. For a multi-tile preview, each tile runs pre-tone, Halide, and post-tone against one immutable snapshot; the existing final target is published only after every tile completes and generation/epoch checks pass.
5. Feed each post-tone tile only after its fence completion and health validation; perform the final publication after whole-snapshot completion.
6. Add per-stage metrics and backend-forced selftest/tonecheck modes.

**Execution note:** Implement invariants before aesthetic tuning. A candidate that wins a single RAW but fails monotonicity, neutrality, or cross-camera direction is rejected.

**Patterns to follow:** `ToneArgs`, `four_zone_y()`, `apply_luma_target()`, `apply_vibrance_saturation()`, local mask composition, and existing selftest direction/range checks.

**Test scenarios:**

1. All 16 four-zone endpoint combinations remain monotone and finite for grayscale ramps.
2. Neutral gray remains neutral under every tone-only control and extreme legal combination.
3. `saturation = -100` remains neutral with vibrance and dehaze enabled.
4. Global and local calls with identical parameters produce the same unmasked formula; mask composition changes only the intended region.
5. Covers AE6. Subject and background remain complementary and LaMa-protected pixels suppress texture/clarity detail.
6. Dehaze remains edge-aware, respects ambient bounds, and does not create negative/non-finite output.
7. Highlights, shadows, whites, blacks, brightness, contrast, texture, clarity, vibrance, saturation, and local exposure each respond continuously at -100, -25, 0, 25, and 100 or their legal range.
8. Covers AE1. A rapid parameter sequence publishes only the newest matching generation and backend epoch.
9. The complete replacement path passes p95/p99 and no-host-image-copy gates at 512x768 and the largest eligible preview, including aggregate tiled copies, handshakes, seams, and whole-snapshot publication.
10. Moderate adjustments show no repeatable corpus regression; extreme adjustments produce the intended naturalness direction before rollout proceeds.
11. Gate G2A emits at least 12 randomized pairs with the locked rubric; at least three qualified RAW editors record per-scenario answers, no blocker is found, and at least two of three prefer Halide on at least 60% of extreme pairs.

**Verification:** The Halide preview path owns every R1 parameter, passes invariant and corpus characterization, performs one bounded fused apply per update, satisfies the complete replacement-path budget at normal and maximum preview extents, and passes G2A before recovery/export work starts.

### U6. Fallback, Backend Epoch, and Engine Recovery

**Goal:** Make fallback session-scoped, generation-safe, observable, export-consistent, and recoverable after one unsafe device failure.

**Requirements:** R7, R9, R10, R12; AE2-AE4; KTD10, KTD11.

**Dependencies:** U5 and G2A.

**Files:**

- `src-tauri/engine/src/lib.rs`
- `src-tauri/engine/src/tone/state.rs`
- `src-tauri/src/lib.rs`
- `src-tauri/src/engine_host.rs`
- `src-tauri/src/commands/mod.rs`
- `src/api/ipc.ts`
- `src/store/index.ts`
- `src/types/index.ts`
- `src/hooks/useRenderLoop.ts`
- `src/components/ToneBackendStatus.tsx`
- `src/styles.css`

**Approach:**

1. Replace the immutable application Engine slot with a host that can atomically snapshot, reconstruct, and replay engine state under `selection_lock`. An unsafe timeout consumes the complete old `Arc<Engine>` graph into a process-lifetime `UnsafeEngineQuarantine`; Arc drainage does not re-enable Drop.
2. Implement the three state axes, effective backend, backend epoch, failure classification, one automatic rebuild, the original-graph quarantine, and a second non-dropping `UnusableEngineHold` for the rebuilt WGSL graph if it later fails unsafely. No third Engine may be constructed.
3. Replay source, masks, body instances, faces, inpaint atlas, warp anchors/field inputs, curve LUTs, and current parameters into a rebuilt WGSL-only Engine.
4. Add status query/event transport and a compact non-blocking indicator without a new settings panel. `Probing` runs during Engine/photo loading and has no badge. Expected `Disabled`, WGSL-default, and `Ready` remain hidden. A safe `Faulted` fallback shows a compact badge with tooltip `Halide 影调不可用，本次会话已切换到标准 GPU 影调。` and an accessible `重试 Halide 影调` action that performs the explicit healthy-device re-probe. `Recovering` holds the last valid canvas frame, suspends new render/export submissions, and shows `GPU 正在恢复…`. `Unusable` keeps the last valid frame and existing editor/project-save controls, shows a persistent non-dismissible canvas error `GPU 恢复失败。请保存工程并重新启动 PixelMaster。`, and makes export return the same actionable error instead of hanging. These hard-coded Chinese strings follow the existing UI convention; this unit does not introduce an i18n framework.
5. Include backend epoch in main render, histogram, curve underlay, levels underlay, and export publication contracts.
6. Keep safe fallback rerenders bounded to the still-current immutable snapshot.

**Execution note:** Add state-machine and replay tests before changing AppState ownership. Treat unsafe timeouts differently from ordinary Halide errors.

**Patterns to follow:** `selection_lock`, `ensure_current_photo()`, region/runtime mask publication, cached inpaint assets, curve point storage, and existing render-generation checks in `useRenderLoop.ts`.

**Test scenarios:**

1. Covers AE3. A safe pre-submit failure rerenders the current snapshot once through WGSL, increments backend epoch, and never publishes Halide output.
2. A stale failed snapshot is dropped; the latest WGSL snapshot renders instead.
3. Covers AE4. Device loss or unknown completion transfers the complete old Engine graph into the non-dropping quarantine, reconstructs once, replays all current source/session state, and returns as WGSL-only without invoking any old Queue/Device/resource destructor.
4. A second unsafe-device failure transfers the rebuilt WGSL Engine graph into `UnusableEngineHold`: the last valid frame remains visible, project save remains available, the persistent Chinese canvas error is shown, export returns that error, no retry or third Engine starts, and application shutdown does not Drop/poll/wait/destroy either retained graph.
5. Capability and AOT initialization failures enter expected disabled or safe-faulted states without a blocking technical dialog; `Probing` is absorbed by the loading state.
6. Preview and export always read the same effective backend epoch after fallback.
7. Backend changes invalidate canvas histogram, curve underlay, and levels underlay; no stale derived image remains.
8. Undo/redo, group reset, individual reset, project save/load, compare, and current photo selection keep their existing semantics across a backend transition.
9. Expected WGSL/Ready states show no badge. Safe Faulted shows the exact fallback tooltip and keyboard-accessible re-probe action; Recovering and Unusable show the exact state content without layout shift or black canvas.
10. Fifty photo/recovery/fallback cycles show no stale source or monotone memory growth on healthy devices.
11. A preview or export request holding an older `Arc<Engine>` is drained or rejected before a normal confirmed-safe swap. The first unsafe graph is consumed into quarantine even after all Arc borrows drain; a second unsafe rebuilt graph is consumed into `UnusableEngineHold`. Two-stage forced-timeout destructor counters for both graphs remain zero through the shutdown-path test.
12. A maximum-pool forced timeout plus WGSL reconstruction stays within the recovery ledger and permanently disables new Halide allocations for the session. A second unsafe failure adds no new Engine allocation because the rebuilt graph was already counted and no third Engine is created.

**Verification:** Every failure category reaches one deterministic terminal state, every committed user-visible state has exact canvas/indicator behavior, the UI and export agree on backend epoch, and one controlled reconstruction restores complete WGSL editing state after device loss without ever dropping or polling an unknown-completion Engine graph.

### U7. Tiled Full-Resolution Export and Parity

**Goal:** Reuse the Halide algorithm and source analysis for full-resolution export within the 512 MiB increment and without tile seams or scale drift.

**Requirements:** R5-R7, R9-R11; AE5; KTD8, KTD9, KTD13.

**Dependencies:** U5 and U6.

**Files:**

- `src-tauri/engine/src/lib.rs`
- `src-tauri/engine/src/tone/contract.rs`
- `src-tauri/engine/src/tone/tile.rs`
- `src-tauri/engine/src/bin/selftest.rs`
- `src-tauri/engine/src/bin/tonecheck.rs`
- `scripts/verify-example-raw.sh`

**Approach:**

1. Add a tile planner that solves both KTD9 memory formulas from the 512 MiB cap: normal Halide operation and one maximum-pool quarantine coexisting with a rebuilt WGSL Engine. Include measured fixed/scratch/retirement reserves, device limits, and kernel neighborhood.
2. Reuse engine-lifetime color/detail/mask/output buffers, pre/post textures, and Halide scratch for each tile; cap the pool low enough that the required quarantine remains inside the recovery ledger.
3. Compute all source sampling and masks in full-image coordinates and crop only the valid destination region.
4. Add halo only when the selected apply stage samples neighbors; source-analysis generation remains full-source and fixed.
5. Record the 64-byte-per-padded-pixel ledger, fixed reserves, derived tile/halo, one-handshake-per-tile cost, peak memory, tile count, per-tile latency, total export latency, and seam/parity metrics.
6. Reject export if the session/backend epoch changes during the transaction.

**Execution note:** Establish full-resolution memory and coordinate characterization before optimizing tile size.

**Patterns to follow:** Current mip selection in `render_rgba()`, source-relative dehaze sampling, and existing mip0-versus-preview effect-increment checks.

**Test scenarios:**

1. Covers AE5. `DSC08947.ARW` default, zone endpoints, and combined extremes export at 4688x7028 with the preview backend epoch and analysis revision.
2. Horizontal and vertical tile boundaries remain below the parity threshold on gradients, hard edges, skin, masks, dehaze, texture, and clarity.
3. Odd final tiles, one-pixel extents, padded rows, and transformed/warped coordinates write only valid destination pixels.
4. The peak-memory report includes shared buffers, textures, analysis, Halide scratch, target, readback, one complete quarantined old Engine graph, and one rebuilt WGSL Engine; both normal and recovery ledgers stay within the +512 MiB requirement.
5. Export completes on an 8 GiB GPU without whole-image Halide buffers, OOM, panic, timeout, or device loss.
6. Preview/full-resolution ROI effect increments remain within the established tolerance for global and local cases.
7. An epoch/source/parameter change during export cancels or rejects the stale result without publishing a mixed-backend file.
8. WGSL fallback export remains unchanged when Halide is disabled or faulted.
9. Full export p95 remains no more than 1.5 times the committed WGSL baseline.
10. The declared <=100 MP, <=16,384-per-dimension source envelope passes synthetic tile-plan/ledger coverage, and the largest licensed live source passes full export; out-of-envelope sources select WGSL before first publication.

**Verification:** The full-resolution path is tiled, memory-bounded in both normal and original-graph-plus-rebuilt-graph recovery states, seam-free, parity-tested, scale-envelope-guarded, and transactionally tied to one source/parameter/analysis/backend snapshot.

### U8. Acceptance Matrix, Rollout, and Operational Documentation

**Goal:** Turn the product, visual, performance, reliability, licensing, and allowlist criteria into repeatable release gates.

**Requirements:** R3-R13; all Acceptance Examples; KTD1, KTD11, KTD12, KTD13.

**Dependencies:** U6 and U7.

**Files:**

- `package.json`
- `scripts/verify-release.sh`
- `scripts/verify-halide-aot.sh`
- `scripts/verify-halide-interop.sh`
- `scripts/verify-halide-release.sh`
- `src-tauri/engine/src/bin/selftest.rs`
- `src-tauri/engine/src/bin/tonecheck.rs`
- `src-tauri/engine/src/bin/halideprobe.rs`
- `tests/raw-corpus/README.md`
- `tests/raw-corpus/manifest.example.json`
- `docs/09-换机交接与后续开发指南.md`
- `src-tauri/engine/halide/THIRD_PARTY_NOTICES.md`

**Approach:**

1. Add feature-off, forced-WGSL, forced-Halide, unsupported-adapter, and release-allowlist verification modes.
2. Extend selftest with interop, invariant, generation, fallback, recovery, tile, and memory assertions.
3. Extend the existing 24-preset real RAW sweep with paired backend, extreme, local, mip, full-resolution, difference, G2A directional-review, and final anonymized blind-review outputs using the locked rubric.
4. Extend corpus metadata with vendor, scenario tags, license provenance, reviewer-panel metadata, and strict decoder/AOT revisions without committing unlicensed RAW files.
5. Produce machine-readable performance/lifecycle reports for normal and maximum preview extents, the full source envelope, the allowlist contention matrix, and maximum-pool recovery quarantine while keeping normal release logs quiet.
6. Document build prerequisites, feature flags, runtime states, fallback diagnosis, patch provenance, validation procedure, and allowlist evidence.

**Execution note:** Treat this as release hardening. Do not default-enable the feature in the same change that first creates a gate; run and review the gate first.

**Patterns to follow:** Existing `verify-release.sh`, strict RAW manifest validation, tonecheck contact sheet/manifest output, and custom-protocol release requirements.

**Test scenarios:**

1. Feature-off release verification passes without Halide prerequisites and reproduces the committed WGSL baseline.
2. Feature-on release verification rejects a missing/mismatched AOT manifest, patch hash, notice, vendor capability, or corpus requirement.
3. Forced WGSL and forced Halide selftests run the intended backend and report the backend epoch.
4. The 24-preset sweep emits paired outputs, difference metrics, full-resolution cases, locked rubric metadata, per-reviewer records, inter-rater summary, and a manifest sufficient for G2A and final blind review.
5. All licensed corpus entries pass SHA-256, decoder revision, dimensions, as-shot, luma, clipping, vendor, scenario, and license checks.
6. The deterministic 500-update report and 50-photo lifecycle report contain no validation error, deadlock, stale generation, unexpected fallback, positive active-allocation delta, or reserved-byte growth beyond the 1 MiB pool allowance.
7. Normal and maximum-preview runs plus compositor/video/GPU contention, cold extent, power-state, delayed-callback, and suspend/resume runs record native fence and callback timing separately; any tuple with a false unsafe timeout remains WGSL-only.
8. Maximum-pool two-stage timeout injection records the original-graph quarantine, the rebuilt-graph `UnusableEngineHold`, zero destructor/poll/wait activity for both through shutdown-path teardown, no third Engine, and <=512 MiB recovery increment.
9. Detailed timing appears only with `PM_PERF_LOG=1` or diagnostics; default release output stays quiet.
10. Release packaging contains Halide MIT and applicable Vulkan/Khronos notices without JIT/LLVM.
11. Generated contact sheets, crops, and comparison images are displayed and reviewed directly in the terminal workflow; path-only reporting is insufficient.
12. Unknown vendors, out-of-envelope sources, and unapproved driver/capability combinations remain WGSL even in a feature-on build.

**Verification:** The release gate produces reproducible machine and visual evidence for every Product Contract threshold, and default enablement remains blocked until an allowlist review records GO.

---

## Verification Contract

### Command Gates

| Gate | Command or artifact | Applies to | Required outcome |
|---|---|---|---|
| Baseline frontend | `pnpm build` | Before U1 and every release candidate | TypeScript and production bundle pass. |
| Baseline Rust | `cargo test --manifest-path src-tauri/Cargo.toml --workspace` | Feature off | Workspace tests and strict configured corpus tests pass. |
| Baseline GPU | `cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin selftest` | Feature off / WGSL | The R13-recorded executable baseline, currently 131 items, passes. |
| Local RAW | `pnpm verify:example-raw` | Development reference only | The known RAW golden, sweep, full export, and manifest checks pass. |
| AOT reproducibility | `bash scripts/verify-halide-aot.sh` | Feature on | Pinned OCI toolchain regenerates byte-identical source, patches, target, objects, runtime, and notices in two clean environments. |
| Candidate falsification | `PM_RAW_CORPUS="$CORPUS_DIR" bash scripts/verify-halide-candidate.sh` | Before U2 / G0A on reference Linux/Vulkan GPU | At least one pinned Vulkan AOT candidate records GPU/driver, target and schedule/object hashes, GPU timing, and peak scratch and clears R3 invariants, <=1024 guide, scratch/analysis ledger, <=300 ms warmed GPU analysis, and blocker-artifact floor on the 12-image/three-vendor subset; CPU evidence is rejected. |
| Native interop | `bash scripts/verify-halide-interop.sh` | Linux/Vulkan GPU runner | Same-device identity, validation, bounded completion, lifecycle, and no-host-image-copy proof pass. |
| Halide Rust | `cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine --features halide-tone` | Feature on | GPU-free manifest, ABI, cache, state, failure-classification, and tile-planner tests pass; live Vulkan proof remains in the GPU binaries. |
| Forced WGSL GPU | `PM_TONE_BACKEND=wgsl cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --features halide-tone --bin selftest` | Feature-on build | Fallback remains authoritative and passes all WGSL checks. |
| Forced Halide GPU | `PM_TONE_BACKEND=halide cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --features halide-tone --bin selftest` | Allowlisted GPU | Halide invariants, interop, generation, and failure tests pass. |
| RAW comparison | `PM_TONE_BACKEND=compare pnpm test:tone-sweep` | Development and release corpus | Paired 24-preset outputs, deltas, contact sheets, and full-resolution cases are generated. |
| Release matrix | `PM_RAW_CORPUS="$CORPUS_DIR" bash scripts/verify-halide-release.sh` | Candidate allowlist device | Build, tests, GPU suites, corpus, performance, reliability, packaging, custom protocol, and diff checks pass. |
| Existing release | `PM_RAW_CORPUS="$CORPUS_DIR" pnpm verify:release` | Feature off | Current release contract remains green. |
| Format safety | `git diff --check` | Every unit and final candidate | No whitespace or patch-format defects. |

The absolute corpus path is an invocation value, not a path embedded in implementation artifacts. Generated visual outputs must be opened through the terminal image viewer and interpreted before a visual gate is marked complete.

### Evidence Matrix

| Product evidence | Primary proof | Required threshold |
|---|---|---|
| Candidate viability | G0A report from the disposable Vulkan AOT harness | At least one pinned Vulkan target/schedule clears invariants, guide-size, Vulkan scratch-growth, warmed GPU analysis-latency, and blocker-artifact floors on the reference GPU/driver before native product integration; CPU/unspecified-backend evidence is invalid. |
| Stage ownership | ABI tests, shader split characterization, forced backend selftests | No double-application; all KTD5 parameters owned by Halide in Ready mode. |
| Native interop | Vulkan validation, `halideprobe`, lifecycle stress | Same physical/logical device and queue; fully initialized allocation before import; exactly three inbound/one outbound copy; identity handoff p95 <=5 ms and p99 <=10 ms; no host image roundtrip, validation error, or double destruction. |
| Bounded synchronization | Probe timing, allowlist contention matrix, and forced timeout injection | One 50 ms preview deadline and one 5 s export-tile watchdog; native fence and host callback delay are separate; timeout quarantines without reuse or old-graph Drop. |
| Supported scale envelope | Normal/max-preview benchmarks, synthetic tile-plan bound, and largest licensed source export | Source <=100 MP and each dimension <=16,384; the source aspect's derived current-UI maximum preview has `targetBackingW <=4,096` and <=25,165,824 pixels; out-of-envelope session selects WGSL before first publication. |
| Source-analysis readiness | Warmed source-open corpus benchmark | Guide max dimension <=1024; analysis p95 <=300 ms; attributable first-Halide-frame delay <=350 ms. |
| Functional invariants | Forced-Halide selftest | Neutrality, monotonicity, finite values, mask isolation, and downstream contracts pass. |
| Preview responsiveness | 30 warmup frames plus 500 seeded 16 ms updates with underlays enabled at normal and maximum preview extents | Engine replacement p95 <=16.7 ms and p99 <=33 ms; selection-lock p95 <=5 ms; fewer than three consecutive and <=1% UI publications exceed 50 ms. |
| Early product direction | G2A qualified RAW-editor blinded review | At least 12 pairs, three qualified reviewers, no blocker, and at least two of three reviewers prefer Halide on >=60% of extreme pairs. |
| Visual naturalness | Manifested multi-vendor qualified blind review with locked rubric | At least three professional RAW editors; >=80% extreme-case preference; per-reviewer and inter-rater record; no repeatable moderate regression or blocker artifact. |
| Preview/export parity | ROI delta and seam checks | Same revision/backend; parity within locked tolerance; no visible seam or scale drift. |
| Full export | `DSC08947.ARW` plus corpus export cases | <=1.5x WGSL p95; <=512 MiB added peak; succeeds on 8 GiB. |
| Recovery | Two-stage maximum-pool fault injection, quarantine/hold destructor counters, replay assertions, shutdown-path teardown, and retained-memory report | Original and rebuilt unsafe Engine graphs are never dropped/polled/waited; one rebuild restores WGSL state; no third Engine is constructed; normal plus both retained graphs stay within the already-counted <=512 MiB recovery increment. |
| Cache correctness | Fingerprint tests plus 50-photo cycle | No stale/cross-photo reuse; ordinary sliders do not rebuild source analysis. |
| Resource stability | Bridge/pool/runtime counters sampled after warmup and each photo cycle | Active allocations return to baseline; reserved bytes stay within 1 MiB of pool high-water; final 40-cycle slope is non-positive. |
| Benchmark identity | Machine-readable report | GPU/VRAM, driver/Vulkan, build, runtime/AOT hashes, ABI, algorithm, source, warmup, cadence, and sample count are present. |
| Packaging | AOT manifest and release artifact inspection | Minimal runtime and notices present; JIT/LLVM absent. |
| Default enablement | Signed-off allowlist report | Every prior row is GO on the exact vendor/driver/capability tuple. |

### Review Requirements

- A reviewer independent of the implementation author inspects every unsafe Rust/C++ boundary, ownership transition, runtime patch, synchronization proof, and device-lost teardown.
- A color-pipeline reviewer inspects tone-domain, alpha, neutral-axis, monotonicity, hue-direction, LaMa, local mask, and downstream stage evidence.
- Visual review uses at least three reviewers with professional RAW-editing experience, the locked artifact rubric and anchor examples, randomized pairs, per-reviewer/per-scenario outcomes, confidence, and an inter-rater summary. Average preference cannot waive a repeatable blocker artifact.
- G2A's early directional report is reviewed before U6/U7; the final U8 panel may reuse qualified reviewers but rerandomizes the full corpus and records an independent final result.
- Any intentional characterization/golden change is reviewed separately from the code that generated it.
- The final dirty-tree audit confirms no RAW, screenshot, contact sheet, AOT build cache, local model, or temporary benchmark artifact is staged.

---

## Definition of Done

### Global Completion

- The pre-Halide PixelMaster baseline is reviewed, verified, committed, pushed, and recorded by SHA before implementation changes.
- U1-U8 are complete in dependency order, including every unit's test scenarios and verification outcome.
- The feature-off build preserves the committed WGSL behavior, custom-protocol release behavior, and existing UI editing contracts.
- The feature-on build proves exact patched-runtime provenance from a byte-reproducible hermetic toolchain, same-device preinitialized native buffers, one bounded interop submission coordinator, bounded completion under the allowlist workload matrix, confirmed-safe normal teardown, process-lifetime unsafe quarantine, and no host image handoff.
- Halide owns the complete approved tone stage for global and local paths; the post-tone path starts at Levels and all later tools remain WGSL.
- The selected source-analysis model is the only product model; rejected experiments and dead-end runtime code are removed from the diff.
- Preview, underlays, histogram, compare, undo/redo, project persistence, fallback, and export agree on source revision, parameter generation, analysis revision, and backend epoch.
- Full-resolution tiled export meets latency, parity, seam, supported-scale, normal-memory, and two-retained-graph recovery-memory gates on the reference 8 GiB system.
- Every safe and unsafe fault injection follows the failure matrix; one device reconstruction restores WGSL without stale state or early resource release, while the original and any second unsafe rebuilt Engine graphs remain non-dropping for process lifetime and no third Engine is constructed.
- The licensed multi-vendor corpus, 24-preset paired sweep, R13-recorded 131-item characterization result, G2A qualified review, final qualified blind review, deterministic 500-update stress, allowlist contention matrix, 50-photo lifecycle, and release packaging gates are GO.
- Normal release logs remain quiet, required third-party notices ship, and no JIT/LLVM runtime enters the package.
- Default enablement remains off until the exact Linux/Vulkan vendor/driver/capability allowlist has a complete reviewed GO record.
- The final diff contains no unlicensed RAW, local screenshots, generated contact sheets, build caches, temporary probes, or unrelated user changes.

### Unit Completion Map

| Unit | Done signal |
|---|---|
| U1 | A fixed hermetic toolchain and source/patch/target manifest byte-reproducibly generate and link a minimal identity AOT runtime while feature-off builds remain independent; G0A proves at least one candidate clears the pre-integration viability floor. |
| U2 | The native interop stop/go gate proves full-allocation initialization before import, same-device buffers, a bounded aggregate maximum-preview tile plan, bounded synchronization under the allowlist workload matrix, confirmed-safe lifecycle, process-lifetime unsafe quarantine, closed recovery memory, and zero validation errors over stress. |
| U3 | Identity split matches `ADJUST` within approved materialization tolerance, locks the versioned tone ABI without changing the 848-byte fallback ABI, and atomically publishes multi-tile previews through the existing final target. |
| U4 | One source-relative guide model is selected by evidence, cached by a complete fingerprint, and shared by preview/export. |
| U5 | Complete global/local Halide tone passes invariants, visual direction, generation checks, normal/max-preview p95/p99 budgets, and G2A qualified review. |
| U6 | Session fallback, backend epoch, exact visible fault states, stale-result rejection, original and second-unsafe non-dropping graph retention, and one-rebuild WGSL recovery pass all fault and shutdown scenarios. |
| U7 | Full-resolution tiled export is scale-envelope-guarded, seam-free, parity-consistent, <=1.5x baseline p95, and <=512 MiB added peak in normal and original-graph-plus-rebuilt-graph recovery states. |
| U8 | Feature-on/off release matrices, corpus, qualified blind review, contention and lifecycle stress, packaging, notices, docs, and allowlist decision are reproducible and reviewed. |
