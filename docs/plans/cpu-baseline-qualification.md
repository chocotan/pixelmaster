# Explicit SSE4.1 CPU baseline qualification

Status: **PASS for explicit target, production AOT generation, native contracts and bounded QEMU Nehalem/Penryn execution**. The detailed evidence below is the isolated v42 target experiment under `build/runtime/cpu-baseline-v42`. Subsequent v43 signed CPU worker, eight product suites, six Qt workflows, actual RAW and clean Debian13 installation also passed; installed-worker Penryn probe/source RPC matches native bytes. Those separate release results are in `v43-release.md` and `debian-target-qualification.md`, not retroactive claims about the original experiment. Physical old-CPU certification and complete model-inference qualification remain unavailable.

The SDK actually accepts **`x86-64-linux-sse41`**. Its canonical string is identical. `target_probe.cpp` checks SSE41 present and AVX, AVX2, AVX512, F16C and FMA absent before compiling a small vectorized Halide function. `small-probe.ll` identifies LLVM `target-cpu="penryn"`; its target feature attribute is `+prefer-no-gather`. The current Ryzen host target, recorded separately, includes AVX/AVX2/AVX512/F16C/FMA. No `host` AOT object is incorporated into the new baseline libraries.

## Source and build scope

The private `snapshot/halide` starts from the complete Halide subproject at checkout HEAD `210fc1667c1335c5bbd9a135c22adc5eab287df0`. The only modification to its existing production files is the CPU branch of `CMakeLists.txt`: `set(_pm_default_target "host")` becomes `set(_pm_default_target "x86-64-linux-sse41")`. CUDA and OpenCL branches, generator schedules, algorithms, LUTs, runtime error handling and resource-budget values are unchanged. This worker does not edit main-checkout CMake, backend selection, scripts or manifests; parent agents may update those files concurrently.

`source-identity.json` records all 57 files present at snapshot time, their original hashes and the modified CMake hash. All **46 Halide-subproject entries** in the v41 `frozen-source-inputs.json` match the original snapshot bytes; `frozen-input-comparison.json` records each comparison. Three concurrently existing untracked files were copied and recorded: `runtime/cuda_native.cpp`, `runtime/cuda_native.h`, and `tests/runtime_native_contract.cpp`. The unchanged CPU CMake configuration does not compile them. Later upstream CUDA edits are not copied back into this snapshot.

The additional `tests/cpu_baseline_dump.cpp` is the original prepared-Portraiture contract with only input/output byte dumps, dimension metadata and AOT target-metadata logging added. It preserves the original synthetic fixtures, native assertions and pixel paths; it implements no replacement pixel processing. The other native tests use their unchanged original sources. Debian C++ contract executables compile with `-O2 -UNDEBUG -march=x86-64`, so their `assert` checks actually execute.

The complete production CMake configuration is used directly, with the original gates and budgets retained. This private target change is an exploration of target feasibility; it does not reissue the source authority or claim that a changed CMake input passed the original authority's source digest gate.

```sh
proof="$PWD/build/runtime/cpu-baseline-v42"
cmake -S "$proof/snapshot/halide" -B "$proof/cmake" \
  -DHalide_DIR="$PWD/build/toolchain/Halide-21.0.0-x86-64-linux/lib/cmake/Halide" \
  -DPM_HALIDE_BACKEND=cpu -DCMAKE_BUILD_TYPE=Release
python3 "$proof/build_serial.py"
docker exec pm-cpu-baseline-v42 bash /proof/run-native.sh
python3 "$proof/collect.py"
```

`build_serial.py` runs the requested production AOT/native-contract targets with `-j1`, records elapsed time and child peak RSS, and checks the existing 3,221,225,472-byte limit. `resource-samples.json` additionally samples RSS and swap for later generators. Sampling started after the first prepared-HDR generator, so zero sampled swap is not a claim of continuous swap measurement for the entire build. The first exploratory parallel build was discarded, its log retained as `build-first-parallel-unqualified.log`, and its complete build directory removed before the serial build. A failed SDK-relative-path probe and an unavailable `/usr/bin/time` invocation produced no qualified output; the final Python runner supplies the measurements. No resource limit was increased.

## Emulated CPU profiles and actual execution

Only the task-owned Debian 13 container `pm-cpu-baseline-v42` is used. It installs Debian `qemu-user` 10.0.13; no host package or user service is changed. `cpuid.cpp` executes CPUID inside each emulator and fails if SSE4.1 is missing or AVX/F16C/FMA/OSXSAVE/AVX2/AVX512F is advertised.

| QEMU profile | SSE4.1 | SSE4.2 | AVX / AVX2 / AVX512F / F16C / FMA / OSXSAVE |
| --- | --- | --- | --- |
| `-cpu Nehalem` | 1 | 1 | all 0 |
| `-cpu Penryn` | 1 | 0 | all 0 |

Actual leaf values are in `cpuid-nehalem.log` and `cpuid-penryn.log`. The Penryn run strengthens the tested feature boundary to SSE4.1 without SSE4.2. These remain **QEMU profile execution results**, not measurements on physical Penryn/Nehalem hardware or certification of every possible SSE4.1 CPU.

The new AOT `source_half_contract` has already passed on native Ryzen execution and both emulated profiles: all 65,536 half encodings in all four channels decode exactly, the finite HDR maximum is 65,504, and 262,144 gamma-transformed values have maximum error `2.72672e-07`. The unchanged source contract is compiled with assertions enabled. No native F16C is needed for this path.

The complete native execution runner exits **0**. Each of the following passes on native Ryzen, QEMU Nehalem and QEMU Penryn: exhaustive source-half contract; existing generator contract; existing custom-mask contract; and existing prepared-Portraiture contract. The latter uses the unchanged 127×95 and 128×96 fixtures with 67×53 regions, covering ordinary preview/export, nonzero Portraiture, full-frame versus prepared tiles, HDR same-region comparison, local/subject/custom mask changes, geometry and parameter invalidation, cleaned source, curves, repair data, trim, zero-coverage behavior, and failed/throwing prepare fallback. It preserves the original allowance for pre-existing HDR differences across partitions and checks exact equality against the original HDR entrypoint at the same region. These small fixtures exercise multiple tiles; large RAW/canvas resource and performance behavior is not certified.

The final single-writer run records the AOT metadata target as `x86-64-linux-no_runtime-sse41` for all ten logged production source/render entrypoints. `qualification.json` stores per-output hashes, differences, metadata and native executable hashes. Its comparisons use the exact two saved f16 input byte streams:

| Comparison | Render outputs | Different outputs | Different bytes |
| --- | ---: | ---: | ---: |
| SSE4.1 native versus QEMU Nehalem | 176 | 0 | 0 |
| SSE4.1 native versus QEMU Penryn | 176 | 0 | 0 |
| Existing `host` target versus SSE4.1 native | 176 | 46 | 387,798 |

Across the existing-host versus new-SSE4.1 comparison, **SDR maximum channel byte difference is 1**, and **HDR maximum finite float absolute difference is `7.748603820800781e-07`**. The maximum raw byte difference across all stored output bytes is **255**, because HDR float representation bytes differ; this must not be described as a 255-level RGB color error. The complete scalar comparison appears in `native-immediate-comparison.json`, with per-file results in `qualification.json`. Changing target therefore preserves these measured small differences, not bit-for-bit identity with the old host ISA. Baseline native and both emulated-profile outputs are bit-for-bit identical.

The serial production build exits 0 in **966.952 seconds**. `serial-build.json` records maximum child RSS **2,959,626,240 bytes**, below the existing 3,221,225,472-byte ceiling. Linux process sampling also stays below the ceiling and reports zero sampled swap; its stated partial-time coverage still applies. CMake re-dispatched some completed render generators while building the separate generator-contract target; the elapsed time includes those duplicate build-system invocations. This is a measured experiment, not a cgroup-enforced source-authority budget certificate.

All **50 generated AOT/runtime objects** were disassembled by `collect.py`: no V-prefixed vector instruction (excluding legacy `verr`/`verw`) and no YMM/ZMM register occurrence was found. This static check is scoped to those objects; it is not a complete ISA verifier for all borrowed shared libraries. Every object is under the unchanged 16,777,216-byte limit. The largest is `pm_u5_render_pixcake_hdr.o`, **8,722,488 bytes**. No PTX file is generated: **0 PTX bytes**. Per-object size and SHA-256 are in `qualification.json`.

While prioritizing prepared execution, an extra runner briefly overlapped the original runner. Those runs were stopped and all their prepared dumps/logs moved to `interrupted-overlap`; they are excluded from the final comparisons. The clean run uses one writer. `execution-retry-note.txt` preserves this fact. Previously passed source/generator/custom-mask results are retained, and the final runner skips their completed markers.

## Observed small-contract cost

The existing runs also provide a bounded timing reference on the same Ryzen host. These are one observation per build, using identical 127×95/128×96 fixtures with file-dump instrumentation; phase timers include dump and contract comparison overhead. They are not a controlled benchmark, isolated kernel timing or a prediction for physical older CPUs. No full-size image was rerun. `prepared-performance.json` retains all native/profile aggregates.

| Mode / summed phase | v41 host target (ms) | SSE4.1 native (ms) | SSE4.1 / host |
| --- | ---: | ---: | ---: |
| SDR original whole | 221.48 | 295.30 | 1.33× |
| SDR prepared tiles | 340.59 | 456.04 | 1.34× |
| HDR original whole | 47.74 | 65.42 | 1.37× |
| HDR prepared tiles | 186.98 | 249.87 | 1.34× |

The slower explicit baseline is a real tradeoff in this observation. QEMU timings are recorded only as execution evidence and must not be interpreted as physical Penryn/Nehalem performance.

## Borrowed Debian dependencies

The AI-loading check deliberately uses the final Debian v41 libraries as separately identified mixed inputs; these are not rebuilt or presented as v42 source-pure outputs. The container installs the real existing `libraw25_0.22.2-1pm1_amd64.deb`, required by `libpm_ai.so`.

| Borrowed input | SHA-256 |
| --- | --- |
| v41 `libpm_ai.so` | `d8091c2ed7de689f49a6a386b353eef6cf4ed1c2bab504398e334af9823da49c` |
| ORT `libonnxruntime.so.1.29.0` | `b81e7ceaba1131e391f94c455d71ecf9af8ec7999d7130beebb79c67a0c7e05d` |
| installed `libraw.so.25` | `f068ea5d5f39900720b7f92d3de66cf0ebcb9bba71d921cf2f16dad1e120c515` |

`ai-init.cpp` actually loads the AI C API, creates and frees an analyzer, loads the real ORT library, retrieves its API/version and calls `CreateEnv`/`ReleaseEnv`. Both Nehalem and Penryn runs exit 0 and report ORT 1.29.0. Analyzer creation is lazy; this is explicitly runtime initialization, **not model loading/inference**. AI initialization is not bypassed or replaced. `dependency-identities.log`, `borrowed-elf-notes.log` and the two `ai-init-*.log`/exit files retain identities and results. The ELF notes do not provide a blanket ISA-minimum declaration, and dispatched advanced instructions inside ORT cannot be treated as proof that all inference paths work on these profiles. `libpm_engine.so` is only inventoried here; its RAW decoding and Qt integration are not qualified by this experiment.

## Public-model inference subset on QEMU Penryn

A follow-up uses the existing Debian 13 ORT **1.29.0** library for real CPU sessions and `Run`, with intra-op/inter-op threads **1/1**, sequential execution, and `ORT_ENABLE_ALL` as in production. No additional provider is appended. ORT profiling independently confirms every executed node has `CPUExecutionProvider`; the Penryn traces include actual convolution execution (28 landmark, 57 SCRFD, 73 YOLO, and the parser count recorded in JSON). This is direct execution of the existing public ONNX graphs, not a replacement product runtime or proof that an original proprietary AI algorithm was ported.

The inputs are saved, fixed-seed, nonzero textured RGB tensors; native and Penryn read exactly the same `.f32` bytes. `make_fixtures.py` checks layout/range/texture and records production source hashes. SCRFD uses its full **1×3×640×640** RGB tensor, `(RGB−127.5)/128`; a 640×640 source needs no resize or padding. Landmark uses **1×3×192×192 raw RGB**, retaining the model-internal normalization. Its 256×256 source and production-test bbox `[64,48,192,176]` produce the exact existing 1.5× crop with inverse coordinates `(x+32,y+16)`; the fixture assertions check its center and origin. These identity resize/crop cases follow the real contract and retain full inference dimensions. No all-zero tensor, altered model, reduced test-only dimension, early face-count return or empty-output shortcut is used.

All requested SCRFD heads are read, even if no face passes a detection threshold. Landmark returns all 106×2 values. The additional YOLO fixture follows the retained `pose.rs` 640-square RGB/255 input path. ResNet18 uses a 512-square texture and the `parser.rs` mean/std arithmetic; its three actual 19-class graph outputs are all read. The currently selected product defaults are **Sapiens2 pose and SegNeXt22 parsing**; those large default models are **not certified** by the extra YOLO/ResNet18 results. No restricted/decrypted PixCake model or original-194/neutral-gray/layout/parsing source is accessed.

| Public model | Output tensors / floats | Native process (s) | Penryn process (s) | Maximum absolute float error | Bit exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `scrfd_2.5g_bnkps.onnx` | 9 / 252,000 | 0.114 | 17.744 | 1.90734863281e-06 | no |
| `landmark_2d106.onnx` | 1 / 212 | 0.064 | 1.065 | 1.19209289551e-07 | no |
| `yolov8n_pose.onnx` | 1 / 470,400 | 0.164 | 16.343 | 0.000823974609375 | no |
| `face_parsing_resnet18.onnx` | 3 / 14,942,208 | 0.264 | 63.206 | 2.86102294922e-06 | no |

Every output has finite values and nonconstant content. Shapes, names, element counts, min/max/sum, raw SHA-256 on both CPUs, per-output maximum/mean errors, relative errors with the stated floor, profile hashes and executed-operator counts are retained in `ai-inference/model-inference-qualification.json` and the individual comparison reports. The reported raw hashes differ; no bit-for-bit agreement or semantic detector/landmark accuracy is claimed. Native process timeouts are 30 seconds and Penryn timeouts 600 seconds per model; all final attempts finish within those bounds. Process times include session construction, inference, output scans and evidence writes, so they are not isolated inference benchmarks.

| Model | SHA-256 |
| --- | --- |
| `landmark_2d106.onnx` | `f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf` |
| `scrfd_2.5g_bnkps.onnx` | `bc24bb349491481c3ca793cf89306723162c280cb284c5a5e49df3760bf5c2ce` |
| `yolov8n_pose.onnx` | `04f6d2416266f2aba6c5ba8b26de33ed9eba3279f972ac02e33f9f1366547586` |
| `face_parsing_resnet18.onnx` | `0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f` |

ORT runtime SHA-256 remains `b81e7ceaba1131e391f94c455d71ecf9af8ec7999d7130beebb79c67a0c7e05d`. Penryn CPUID again reports SSE4.1=1, SSE4.2=0 and AVX/AVX2/AVX512F/F16C/FMA/OSXSAVE=0. The native and emulated processes use the same Debian runtime/library bytes; the existing source/Portraiture render qualification was not repeated.

The first optional-parser probe assumed a single output and rejected the real three-output graph before `Run` on both CPUs. Those failed logs remain under `ai-inference/extra/{native,penryn}/parser`; `parser-metadata.log` records the actual graph metadata. The independent `parser-three-output` retry changes only the probe output-count expectation and reads every output at the original input dimensions. It does not change the ONNX model or weaken finite/readback checks.

Evidence/reproduction: `ai-inference/infer.cpp`, `make_fixtures.py`, `run.py`, `compare.py`, `fixtures.json`, `identity.json`, per-profile logs/profiles/raw outputs, the optional-model subdirectories and `SHA256SUMS`. Re-running `run.py` preserves completed passing attempts. No host packages, GPU tests, main source files, manifests or source authority were modified. Other model families, Rust application end-to-end AI integration, actual scene accuracy and physical legacy CPUs remain unqualified.

## Parent integration required before release

The exact CPU target to synchronize is `x86-64-linux-sse41`; the AOT generator invocation appends the normal `-no_runtime` feature when using the separate runtime. Parent-owned integration must update the CPU branch in Halide CMake, `pm-halide-worker/build.rs`, `engine/src/backend_selection.rs`, `scripts/build-halide-portable.sh`, related CPU target expectations/tests and the CPU portable authority/artifact identities together. CUDA `host-cuda-cuda_capability_86` and OpenCL `host-opencl` mappings must retain their own values. The changed shared CMake/source identities must be handled through the real parent source-freeze/authority process, not edited to pretend an old attestation covers these objects.

No official worker or target package is issued here. No true original-194, neutral-gray, layout or parsing refusal path is modified. Large RAW decoding, Qt installation, model inference beyond the explicitly tested public-model subset, physical old-CPU hardware, GPU performance and whole-product compatibility remain outside this bounded native/emulator proof.
