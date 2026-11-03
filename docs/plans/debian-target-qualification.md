# Debian native target qualification

Current result: **v41 final PASS on Debian 13 with the separately delivered official LibRaw 0.22.2 runtime package**. The final source, two-package installation procedure, real 4688×7028 RAW result and installed AOT32 check are recorded in the final section below. Earlier debug, v38 release and v41 candidate sections remain historical evidence.

The initial debug-worker qualification used an isolated, exact snapshot of commit `15ba3b7c59de16d749e1b2f360cc1fd856ac0d48`. The final release qualification uses that same snapshot plus exactly two files copied from the primary checkout: `src-tauri/pm-halide-worker/build.rs` and `scripts/build-debian-package.sh`. It is **not** a pure `15ba3b7c` source build. Other concurrent CMake, tone, cache and backend edits are excluded. The snapshot's original portable authority is retained because the v38 CPU AOT manifest attests its complete file digest.

All generated files are under `build/debian-native` and `build/evidence/debian-qualification`. The historical debug-worker output remains in `trixie`; the final release output is in the new `trixie-release` directory. Final evidence is under `build/evidence/debian-qualification/release`. Task-owned containers are `pm-debian-bookworm`, `pm-debian-trixie`, `pm-debian-trixie-install`, and the new clean `pm-debian-trixie-release-install`, each limited to four CPU cores. No host dependencies were installed. Existing user services, older releases, backend workers and unrelated containers were not changed. Models are mounted separately read-only and are not distributed.

## Debian 12 result

The existing `rust:1-bookworm` image supplies Debian 12, GLIBC 2.36 and Rust 1.98.1. Native apt dependencies provide Qt 6.4.2 and LibRaw 0.20.2.

Two independent blockers prevent using the unchanged sources and attested CPU archive on this target:

- A real native C API build fails in `engine/src/raw.rs:324–326`: LibRaw 0.20.2 has no `libraw_data_t.rawparams`. The build log contains three E0609 errors. Preserving the decoder's allocation limits requires a deliberate compatibility change or a newer LibRaw build; no source workaround was made here.
- A whole-archive executable link against the v38 CPU AOT archive fails with undefined `__isoc23_strtol`. GLIBC 2.36 cannot provide that symbol. Existing Arch engine and CPU worker executables also require GLIBC 2.43, so lowering package Depends cannot make them Debian-compatible.

Evidence: `bookworm-initial.txt`, `bookworm-native.log`, `bookworm-aot-link.log`, `old-aot-undefined.txt` in the evidence directory. The new build entry point explicitly rejects Debian 12 before building.

## Debian 13 target and build choices

A new task-owned container uses `docker.m.daocloud.io/debian:trixie-slim`, pulled with digest `sha256:f6b08b09a05725f9431502d3b5714f5c4576e82c1a84fa1debe0c24a7e0c3ec4`. This run identifies itself as Debian 13.7 amd64, GLIBC 2.41, Qt 6.8.2 and LibRaw 0.21.4. Rust 1.98.1 is copied from the existing Rust image into the new container; Cargo sources are seeded read-only from the host cache and copied into container storage.

The old CPU AOT archive has SHA-256 `8516a4f54b5b0427d3c93650bb3c532e4f2b73f572df256544dec8a601a21124`. A whole-archive link succeeds on Debian 13 without symbol shims. The original manifest, archive and extracted preview/export objects are supplied to the existing worker build script; its authority, archive members and object hashes remain enforced.

Qt, `libpm_engine.so` and `libpm_ai.so` are rebuilt in release profile against Debian target dependencies. In the historical first stage, CPU worker Rust orchestration used debug profile because `PM_HALIDE_DEV_AOT_DIR` explicitly permits only unoptimized debug builds. The final stage uses the parent's new `PM_HALIDE_PORTABLE_AOT_DIR` entry point and actually compiles the CPU Rust worker with `--release`; the original dev restriction remains enforced. Portable reuse is limited to CPU/OpenCL, rejects simultaneous dev reuse, and still verifies the whole portable authority digest, artifact hashes, requested target, archive member list, sealed link archive and preview/export member bytes. The Halide AOT machine code remains the original optimized, attested v38 CPU code. No GPU backend or Halide generator is rebuilt.

The CPU AOT was generated for the original host target, so this run establishes execution on the current host CPU only; it does not establish an older x86 CPU instruction-set baseline. CUDA/OpenCL execution is outside this CPU-target qualification. The same ONNX Runtime and native AI C API runtime are retained, with external models; this run validates runtime loading, not every model's inference.

## Reproduction entry point

`scripts/build-debian-package.sh` runs inside a prepared Debian 13 container. It requires an isolated Git checkout and these environment variables:

```sh
export PM_DEBIAN_SOURCE=/work/source
export PM_DEBIAN_OUTPUT=/work/trixie-release
export PM_DEBIAN_AOT=/work/aot-cpu
export PM_DEBIAN_ORT=/old-app/bin/onnxruntime-gpu
export PM_MODELS=/models
export CARGO_TARGET_DIR=/work/target-trixie
export RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo
export PATH=/usr/local/cargo/bin:$PATH
bash /work/source/scripts/build-debian-package.sh
```

The entry point builds locked Cargo dependencies, verifies/relinks the CPU worker, builds Qt with four jobs and invokes the existing `build-qt-package.sh`. It leaves package versions and manifests unchanged. The existing Qt installation rule reads the common Halide license from an `aot-cuda` path; the private staging directory supplies that license only, with no CUDA worker or CUDA manifest.

The selected target dependency scan must succeed through `dpkg-shlibdeps`; `PM_DEB_DEPENDS` is not used. A separate minimal Debian 13 container installs the actual package with apt, checks dpkg state and apt dependency consistency, and runs the repository's package verifier against `/opt/pixelmaster`. The additional `installed-pixels.py` decodes exported JPEG pixels, checks nonconstant RGB content and compares adjusted output against an independent base export.

## Historical debug-worker results

The following results and hashes belong to the preserved first-stage debug-worker package, not the final release-worker package. Build/package, clean-container apt installation, apt dependency check and installed-package Qt verification passed. The installed worker runs through a sealed memfd; its executed-byte hash matches the installed CPU worker. Pixel validation exit code: 0. The exported RGB image is 96×64; its decoded pixel statistics and adjusted-versus-base comparison are in `installed-verification/pixels.json`.

Artifact SHA-256:

- `pixelmaster_0.1.0_amd64.deb`: `5354312208572428599723f676070aae4d3baab1e08e3df0e61420a40abe2103`
- `pixelmaster-qt-linux-x86_64.tar.gz`: `378d35028e3b345d42565ec239e2bda11a99c5ed61a7416bfd1b10d4bb71d79a`

Wall time including both OS checks, apt downloads, target builds, packaging and clean installation: 494 seconds. The successful cached rebuild/package retry took 67 seconds (05:19:30–05:20:37 UTC); the initial standalone Debian 13 release native C API build took 37.44 seconds and the CPU Rust worker took 4.13 seconds.

ABI maxima observed: Qt GLIBC 2.35 / CXXABI 1.3.15; target engine and AI GLIBC 2.39; CPU worker GLIBC 2.38 / GLIBCXX 3.4.21; ORT GLIBC 2.28 / GLIBCXX 3.4.22. These are ELF symbol maxima, not a compatibility claim for an older Debian distribution; dependency resolution and execution were checked on Debian 13.

Primary logs: `trixie-native.log`, `trixie-worker.log`, `trixie-package.log`, `trixie-dpkg-install.log`, `trixie-installed-verify.log`, `trixie-pixels.log`, `target-abi-summary.json`, `qualification-summary.json`. The initial missing-ORT install-rule failure is preserved in `trixie-package-first-configure.log`; the new entry point stages ORT before CMake configuration. The initial pixel helper incorrectly assumed a normal filesystem executable path; the corrected check compares executed worker hashes, preserving the runtime sealing behavior.

## Final release-worker qualification

Final result: **PASS**. The source is snapshot commit `15ba3b7c59de16d749e1b2f360cc1fd856ac0d48` plus the two explicitly copied files below. Their SHA-256 values identify the complete copied file contents, not a claim that the build used an unmodified commit:

| Source file | SHA-256 |
| --- | --- |
| `src-tauri/pm-halide-worker/build.rs` | `d707f2a49e0f495c1e98b604e29d16490a3410889f5449547e579b87233c0cd0` |
| `scripts/build-debian-package.sh` | `013e28a736f26466709af4aab4eddff0c2827b8148f2b42015ca2f6baedcdf6a` |
| Original snapshot `portable-aot-manifest.toml` | `f46088966cc618c02016487ab32a029f31aa3213c122c463265e228319a5dd6e` |

The isolated checkout reports only the modified worker build script and the added Debian entry point. No current primary-checkout portable manifest or parallel implementation changes were copied. The copied file hashes still match the parent's versions at the end of qualification. `release/source-identity.json` and `release/rust-source-profile.json` retain source, Cargo manifest and lockfile identities.

The actual entry point built `pm-halide-worker` using `--no-default-features --features halide-cpu --release --bin pm-halide-worker`. Cargo reports `Finished release profile [optimized]` in 6.31 seconds; workspace release settings are thin LTO and 16 codegen units. Qt and the native C API libraries also use release builds. The entire build/package run took 71 seconds, from 2026-11-03 05:28:43 to 05:29:54 UTC. Existing `/work/target-trixie` Cargo artifacts were reused; Qt was built in the fresh `/work/trixie-release/qt` directory. Neither the historical `trixie/release` directory nor any other release was deleted. The release-exists guard was also executed against the old directory and correctly exited 2.

The original v38 CPU AOT archive and manifest remain unchanged. Release and debug worker `probe` JSON and `aot-build-identity` JSON are exactly equal, including contract version 8, CPU backend, `host` target, manifest digest and artifact hashes. Installation preserves this identity. The release worker's ELF symbol maxima are GLIBC 2.38, GLIBCXX 3.4.21 and CXXABI 1.3.9. These observations retain the host-CPU and Debian-13 scope described above.

The fresh `pm-debian-trixie-release-install` container records its initial package inventory before installing test prerequisites. Apt installed the actual new `.deb`; dpkg reports installed state, `apt-get check` passes, and package verification runs against `/opt/pixelmaster`. All final build, installation, dependency, Qt and pixel checks exit 0. Qt imports the 96×64 chart, applies the adjustment, exports JPEG and captures the UI offscreen; loader evidence confirms the packaged engine, AI and ORT libraries. Observed worker executables are sealed-memfd paths and their executed-byte digest equals the installed release CPU worker. Models remain external and mounted read-only.

Both the adjusted JPEG and the independent base JPEG have exactly the same file bytes and decoded RGB pixels as the preserved debug-worker outputs. Adjusted RGB standard deviations are `[81.04363823774924, 79.58513245987231, 127.1423368815484]`; adjusted-versus-base mean absolute differences are `[19.094075520833332, 19.538411458333332, 0.4788411458333333]`.

| Image | Decoded RGB SHA-256 | JPEG SHA-256 |
| --- | --- | --- |
| Adjusted export | `489ca47cb2d1ca801facbef971d32b414737d84743573d674a483fa523de72c0` | `8bcba6723fb6b95972a44ea7d5f911fb0e21c52e1c8c839416cfc24f3585585e` |
| Base export | `4c4580ce35104df0a8fe9d96b3e7c69916c4c1023ca815e5acc08628e1dd5a35` | `3bfd022c8049568f1649c48d83bf0b583f003d7088d0dcea887ee7b2a525ffba` |

Final output directory: `build/debian-native/trixie-release/release`. Complete release artifact SHA-256 values:

| Artifact | SHA-256 |
| --- | --- |
| `pixelmaster_0.1.0_amd64.deb` | `c990ea1659ab4f29d9f7153fad8a84a88a4727ec2707298769a69ce806f2cf93` |
| `pixelmaster-qt-linux-x86_64.tar.gz` | `8889e29e238f8fc25a2ef600c3f89d891cc1537009eaaa1a2b69734f13730a95` |
| Packaged `bin/pixelmaster-qt` | `fff2c1fa06df441de46ced4d2defe890e69154f72b463c9ce168f187eb2b25a9` |
| Packaged CPU release worker | `06102cb4a53aea328c61a6ab13034a30d648e089d5e31e424b605756e6041288` |
| Packaged `libpm_engine.so` | `483717a841d51e018cbf391c4efb09550c72ac801cf384738aad336e73a0426b` |
| Packaged `libpm_ai.so` | `7718538bab2879db893458a21b0a40869f89433e79e83c604daa8480bb5daf32` |
| Reused v38 `libpm_halide_u1.a` | `8516a4f54b5b0427d3c93650bb3c532e4f2b73f572df256544dec8a601a21124` |
| Reused `aot-build-manifest.txt` | `55ebf36315e3dedc738049cdd0fce37d36f00f5749ed126b2419ecd97d2542a2` |

The historical debug `.deb` and tarball were rehashed and still match the values in the historical section. The standalone debug worker remains `bc170f2bfad3a58790e1f2ec8870a2a838862edd3cb9b30fbf83cbcf57a17aef`.

## Release reuse negative checks

`release/negative-probes.py` invokes the actual Cargo-compiled release `build-script-build`, whose binary SHA is recorded in `release/negative-results.json`. A small private directory supplies the original authority and copied AOT artifacts. Each case changes only the relevant environment or bytes; all eight fail with exit 101 and the expected gate message, before any native recompilation:

- Original `PM_HALIDE_DEV_AOT_DIR` with release `OPT_LEVEL=3`, `DEBUG=false`: rejects the profile.
- Portable reuse with the CUDA backend: rejects the backend.
- Both reuse directories present: rejects the conflicting inputs.
- AOT manifest target changed: rejects the requested target.
- Manifest linked-archive hash changed: rejects the artifact digest.
- Original portable authority bytes changed: rejects the whole-authority digest.
- Archive bytes changed: rejects the linked-archive digest.
- Preview object bytes changed: rejects the object digest.

No defect was observed in the new reuse gates. The successful real Cargo release build also traverses the existing archive-member, authority and sealed-memfd link validation. GPU compilation and execution were not repeated.

Final evidence is under `build/evidence/debian-qualification/release`: `qualification-summary.json`, `build.log`, `source-identity.json`, `build-comparison.json`, `negative-results.json`, `dpkg-install.log`, `dpkg-status.txt`, `dependency-check.log`, `installed-verify.log`, `installed-verification/result.json`, `installed-verification/pixels.json`, and `installed-verification/pixel-comparison.json`. `SHA256SUMS` indexes the report, new artifacts and evidence. Initial launch failures are retained as `build-first-env.*` (missing container Rustup environment) and `dpkg-install-first-not-ready.*` (apt attempted before package creation); successful retries have separate final exit files. No gate was disabled or bypassed.

## v41 CPU candidate qualification (preserved historical candidate)

The v41 CPU candidate passes Debian 13 clean-container installation and the installed 96×64 Qt pixel checks. This is a **candidate**, pending a new source freeze for the subsequent OpenCL Portraiture deadline change in `engine/src/halide_client.rs`, `engine/src/halide_engine.rs`, and `engine/src/product_halide.rs`. The already built candidate is retained; a subsequent final package must use a new output directory.

Source: `15ba3b7c59de16d749e1b2f360cc1fd856ac0d48` plus the complete frozen tracked binary diff, SHA-256 `fce0f71fbc21c8c17611039a2bd04fed98035ec9a45c4362d89d886cfe0abfb2`, and four explicit task additions: `scripts/build-debian-package.sh`, `engine/tests/halide_portrait_export_cache.rs`, and the Halide `source_half_contract.cpp` / `prepared_portraiture_contract.cpp` tests. It is not a pure-commit build. The 630-file source list has SHA-256 `2900d44c8a60a814be1c69c4e840239590cb8af1916a33d7bc0eed3ec70cad06`. All 47 master-frozen AOT source inputs match, with the final backend selection source recorded separately; `48-source-inputs.json` contains those 47 inputs plus backend selection. The snapshot includes AOT pipeline revision 32, prepared export cache changes, software-half sources and the 20-second OpenCL cold-probe deadline. The copied current portable authority is `82a57cff4b3023893ea7af2ad77851a4585d2de2c2556ef76fd2e9941b61f985`, and CPU AOT archive is `0514777b7ffc391d1a04d6a8c6cfb9591d9fba83fee89fc5d4a48c6307aac5e5`.

Outputs are isolated under `build/debian-native/v41-trixie`, evidence under `build/evidence/debian-qualification/v41`. Qt, engine and AI compiled in release profile; the CPU release worker compiled in 4.35 seconds through the unchanged strict `PM_HALIDE_PORTABLE_AOT_DIR` entry point. Packaging resumed after repairing the private snapshot's Git HEAD and container safe-directory setting; no source bytes changed. The failed packaging stage and premature apt attempts remain in the new evidence directory. No prior package or source directory was replaced.

| Candidate artifact | SHA-256 |
| --- | --- |
| `release/pixelmaster_0.1.0_amd64.deb` | `2a20622a9241c11495d91eceed2edafaf81cda320bc065d9e9208d528dbe77aa` |
| `release/pixelmaster-qt-linux-x86_64.tar.gz` | `7d8eb3fd59c8e579b3daf8bd7c83065578bd3482ae7c4a3e027db545352997a4` |
| CPU release worker | `2194e09bc5e6895f759175919d157efce6c6e4fbe2bb2c3a12406b846037c016` |
| `libpm_engine.so` | `da06c1b9f550f95a7042b94bb91db09d03ab5fcf96e51167508dd7fc5e206253` |
| `libpm_ai.so` | `7c8d156c2abeeed66ccee04717de1e9d7525746fa1b9cd7427f482a63376cb1e` |

The new four-CPU `pm-debian-v41-trixie-install` container records its original Debian package inventory, installs the complete `.deb` using apt, and passes `apt-get check`. Installed Qt imports a chart, adjusts it, exports JPEG and saves an offscreen screenshot. The actual sealed memfd worker bytes match the candidate CPU worker SHA above. Installed and staged probe/AOT identity JSON are identical. The 96×64 decoded adjusted/base differences remain `[19.094075520833332, 19.538411458333332, 0.4788411458333333]`; adjusted RGB standard deviations remain `[81.04363823774924, 79.58513245987231, 127.1423368815484]`. The old certified release and historical debug `.deb` / tarball were rehashed and match every previously recorded value.

An additional real `DSC08947.ARW --portrait 0 85` export exits 0 in 54.53 seconds with unchanged product deadlines, produces a nonconstant JPEG, and logs exactly one `Portraiture prepare 4689x7041 status=0 cached=1`. Its JPEG is **4689×7041**, so the requested **4688×7028** reference-size qualification has **not passed**. An independent Debian LibRaw 0.21.4 development probe also reports a different 5120×7168 size; the discrepancy is retained as an unresolved extra-check limitation, not relabeled as a native-dimension pass. Full logs, the original failed reference check and decoder probe are retained. No timeout or cache validation was relaxed. GPU execution, a generic older x86 CPU baseline and complete model inference coverage are outside this CPU candidate qualification.

Candidate evidence: `v41/qualification-summary.json`, `source-identity.json`, `source-files.json`, `48-source-inputs.json`, `v41-source-checks.json`, `installed-verification/result.json`, `installed-verification/pixels.json`, `raw-export/result.json`, `raw-export/app.log`, `libraw-metadata.json`, and `SHA256SUMS`.

## v41 final qualification with LibRaw 0.22.2

Result: **PASS**, scoped to Debian 13 amd64, the current host CPU, installed Qt chart pixels and the real `DSC08947.ARW --portrait 0 85` export. Final output is isolated under `build/debian-native/v41-trixie-final`; evidence is under `build/evidence/debian-qualification/v41-final`. The candidate and both historical releases were rehashed and remain unchanged. No host dependency was installed or replaced.

The final snapshot preserves all 630 candidate source files, with exactly these three complete files replaced from the parent checkout after `source-ready.status=0`:

| Final source file | SHA-256 |
| --- | --- |
| `src-tauri/engine/src/halide_client.rs` | `035dd76986e6c81463f08e977d99e33f9f803c53d588acff430f8ade5e4e09eb` |
| `src-tauri/engine/src/halide_engine.rs` | `af6e01502439a4c06c337ac45970e3ad0355e004856a14d727fa0527ba229d00` |
| `src-tauri/engine/src/product_halide.rs` | `25fe377a60aa7729aa0eb48545bf9135ee2e8d73d03cc299a8348e22281635b4` |

All three match the parent's `product-source-final.json` and primary checkout at final collection. No other new primary source was copied. The source-ready indication applies to these three final replacements; the remaining source identity is inherited from the candidate. `source-identity.json` and `source-files.json` retain the complete mixed-snapshot identity. The portable authority remains `82a57cff4b3023893ea7af2ad77851a4585d2de2c2556ef76fd2e9941b61f985`, and CPU AOT archive remains `0514777b7ffc391d1a04d6a8c6cfb9591d9fba83fee89fc5d4a48c6307aac5e5`. CPU `host` target and strict reuse validation are unchanged. The frozen `scripts/build-debian-package.sh` was not edited.

### Decoder dependency and installation

The host uses LibRaw 0.22.2; Debian 13 apt supplied 0.21.4. The preserved candidate's actual JPEG was 4689×7041 and did not meet the 4688×7028 requirement. Bounded project/toolchain/local-cache discovery found no available 0.22.2 source archive. The official `https://www.libraw.org/data/LibRaw-0.22.2.tar.gz` archive was fetched into the task container, pinned by SHA-256 `de86b035655accff8d4010f1a221fdf50d353cb7b1422ba26f14a0db92612cfa`. The upstream GitHub `0.22.2` annotated tag object is `24fa7e5463cbf8b8615dbd2b16c933a294d52400`, resolving to commit `b93f6e45c194f5df9b02a43b1af9a54b4f41f33f`; the actual build input is the separately hashed official release archive.

Unmodified upstream sources were built with Debian debhelper, standard hardening flags, shared libraries, JPEG, LCMS2, zlib and OpenMP support; examples and static libraries were disabled. `dpkg-buildpackage` produced `libraw25_0.22.2-1pm1_amd64.deb` plus matching build-only `libraw-dev`. The runtime has real SONAMEs `libraw.so.25` and `libraw_r.so.25`. `dh_makeshlibs -V` generated package-owned `libraw 25 libraw25 (>= 0.22.2)` and `libraw_r 25 libraw25 (>= 0.22.2)` entries. The engine cache was cleaned before rebuilding to regenerate bindgen bindings against the new headers. No `raw.rs`, crop, image-boundary or pixel workaround was made.

The unchanged application packaging scan succeeded through `dpkg-shlibdeps` and naturally generated `Depends: libraw25 (>= 0.22.2)`. It did not override Depends or ignore missing libraries. Existing scanner warnings about staging paths, `$ORIGIN` and Debian usr-merge diversions are retained in `shlibdeps.log`; the actual installed engine requires `libraw.so.25`, and clean apt installation plus `apt-get check` pass. The first LibRaw packaging attempt omitted ownership of installed libtool/license files; the corrected package explicitly accounts for those files and preserves the failed log.

A new four-CPU `pm-debian-v41-final-install` container records its pristine package inventory, installs verification prerequisites, then installs the real target dependency before the application. From the delivered release directory, the required installation order is:

```sh
sudo apt-get update
sudo apt-get install ./libraw25_0.22.2-1pm1_amd64.deb
sudo apt-get install ./pixelmaster_0.1.0_amd64.deb
sudo apt-get check
```

The development package is needed only to reproduce the build. Its SHA and the official source archive SHA are retained in the final report. The app tarball also requires the LibRaw 0.22.2 runtime dependency. Models remain external and mounted read-only.

### Installed execution and pixels

Installed worker probe and AOT identity equal the staged final worker's values. Apart from its build-directory location, AOT identity equals the candidate's. The actual Qt child is a sealed memfd, whose executed-byte digest equals installed CPU worker SHA-256 `9c0737e887e4c00564b179b9d0b715bfe261fdc859d5d161ebf96ba1178f1b28`. A separate real socket/SCM_RIGHTS test sends a sealed 2×2 source to the installed worker: AOT revision **32** returns a frame with revision 32, while revision **31** returns `stale-revision`. This checks the installed executable's revision behavior directly, rather than inferring it only from source constants.

Both adjusted and base 96×64 JPEG bytes and decoded RGB pixels exactly equal the candidate's. Adjusted/base mean absolute RGB difference remains `[19.094075520833332, 19.538411458333332, 0.4788411458333333]`, and adjusted RGB standard deviations remain `[81.04363823774924, 79.58513245987231, 127.1423368815484]`. Their JPEG and RGB digests remain those recorded above.

The identical independent LibRaw probe now reports `0.22.2-Release`, **4688×7028**, 16 bits and three colors on both host and clean Debian container. The actual installed Qt RAW export exits 0 in **54.99 seconds**, writes a nonconstant **4688×7028 JPEG**, and records exactly one `Portraiture prepare 4688x7028 status=0 cached=1`. Product deadlines remain unchanged. Input RAW SHA-256 is `f9540f40f384425ac4d8e983c21803c8210aa595ed2dc9b00792c7ac5cac1088`; exported JPEG SHA-256 is `a45a4eb899e3e8adc7080f02307b667796ee56ffb901e30f131f3c992ba3fd43`, and decoded RGB SHA-256 is `6d7852a6e01255535c5957615fa2d162d79e79c5b38730f6ab9aa79ad1913475`. RGB standard deviations are `[52.521328484538635, 43.40711967232098, 42.39609414231174]`. This resolves the requested size check using the real decoder dependency, with no manual crop or hardcoded image-size change.

### Final artifacts

All following paths are relative to `build/debian-native/v41-trixie-final/release`:

| Artifact | SHA-256 |
| --- | --- |
| `pixelmaster_0.1.0_amd64.deb` | `0bbd602623594285b76568f2cf2a1914dba5632c847fc7ead1cc9d790c416db7` |
| `libraw25_0.22.2-1pm1_amd64.deb` | `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e` |
| `pixelmaster-qt-linux-x86_64.tar.gz` | `311ad4b5d057d196288bf491b5e18d72eb6a11798310889da0e29dc274db8e18` |
| `pixelmaster-qt/lib/libpm_engine.so` | `738612cf72c841f9f21e3e22b283ebd0f7d3f764e06d330293921f80bec75da7` |
| `pixelmaster-qt/lib/libpm_ai.so` | `d8091c2ed7de689f49a6a386b353eef6cf4ed1c2bab504398e334af9823da49c` |

Reproduction helpers are generated task evidence, outside the frozen application snapshot: `build-libraw.sh`, `run-build.sh`, `run-install.sh`, `installed-pixels.py`, `installed-aot32.py`, `raw-export.py`, and `collect-final.py`. `qualification-summary.json`, `source-identity.json`, `source-files.json`, `libraw-source.json`, `installed-aot32.json`, `installed-verification/result.json`, `pixel-comparison.json`, `raw-export/result.json`, actual install logs and `SHA256SUMS` provide the final checks and artifact index. GPU execution, older x86 CPU ISA compatibility, full model inference and cross-platform RAW pixel identity beyond the measured dimensions are not claimed. Original PixCake194, neutral-gray, layout and parsing sources were not changed by this finalization.

## v42 final Debian 13 native package qualification

Result: **PASS** for Debian 13 amd64 native Qt, engine/AI C API and CPU release worker, a clean apt installation, the installed 96×64 chart/JPEG/PNG checks, installed AOT32 acceptance / AOT31 rejection, and the real full-size RAW Portraiture export. New artifacts are isolated in `build/debian-native/v42-trixie-final/release`; complete evidence is in `build/evidence/debian-qualification/v42-final`. Existing v41 artifacts were rehashed unchanged.

Source identity is HEAD `210fc1667c1335c5bbd9a135c22adc5eab287df0` plus the complete tracked binary diff SHA-256 `9d313570112a473a2c805b94d76b952d397592874eec4b80295b5f56627637c8` and 10 explicit task additions. This is **not a pure-commit build**. `source-files.json` lists all 645 source file hashes (list SHA-256 `d3d99e5142878fd1854e80b07c3afe3e9bdd04832f4716ee3b48a1455a906ae6`). All 56 frozen inputs match, including builder `adeef834…`, CMake `aee37203…`, and portable authority `07f171783ac2578f94ea79b988805744739145b2b82d8ad92652534935527987`. The snapshot includes the new five-module CUDA implementation sources; this Debian deliverable builds only the CPU backend. No models, ZIP archive, keys, build tree or private plaintext configuration were copied.

All native components were built in Debian 13 with GLIBC 2.41, Qt 6.8.2 and official LibRaw 0.22.2 headers. The unchanged Debian entry point built release engine/AI, the release Rust CPU worker and Qt. The strict formal CPU producer supplied its completed manifest and archive; the private copy preserves the manifest exactly. Preview/export objects were extracted with `ar p` from that same archive. The linked archive SHA-256 is `26278e48c273d23387dc0a2c5258c61c16609bb5fc3b79abff385c217b9403be`, target `x86-64-linux-sse41`; installed, staged and producer embedded identities match apart from their build-directory path.

The fresh `pm-debian-v42-final-install` container recorded its pristine inventory, installed the real `libraw25_0.22.2-1pm1_amd64.deb` first and then the application using apt, and passed `apt-get check`. `dpkg-shlibdeps` naturally generated `Depends: libraw25 (>= 0.22.2)`; there is no dependency override. Use the same two-package installation order documented for v41 above or `release/INSTALL-DEBIAN.txt`. The supplied LibRaw runtime SHA-256 remains `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e`.

Installed Qt loaded packaged engine/AI/ORT, exported a nonconstant 96×64 JPEG and PNG UI capture, and used a sealed-memfd CPU worker with executed-byte SHA `c5c957487faad5c175a8d4327589a68e52f9d33d3e1f33c8d54054e68f658f58`. Independent base/adjusted exports differ; RGB mean absolute differences are `[19.09521484375, 19.538899739583332, 0.4788411458333333]`. A real socket/SCM_RIGHTS exchange with the installed worker accepted AOT32 and rejected AOT31 as stale.

Actual installed `DSC08947.ARW --portrait 0 85` export exited 0 in **66.73 seconds**, produced a nonconstant **4688×7028 JPEG**, and logged exactly one `Portraiture prepare 4688x7028 status=0 cached=1`. Product 30-second/5-second deadlines were preserved. JPEG SHA-256: `e465820230c0113699708cebc80bf87769072aeb77e305a0d7447a8ce40ece95`; decoded RGB SHA-256: `7d35c3d9d0e7724085ea29d6e2e39b845729022155837ed0ff45caceb0a1fb6a`. No crop or size workaround was applied.

An additional installed-worker check ran `qemu-x86_64 -cpu Penryn /opt/pixelmaster/bin/pm-halide-worker-cpu` directly: probe and embedded identity match native execution, a sealed nonconstant 2×2 f16 source produces exactly the same RGBA8 bytes as the native worker, AOT32 renders successfully, and AOT31 is rejected. The full worker child process is emulated. This establishes that bounded worker/RPC case; it does not claim an emulated Qt/AI application chain or physical old-CPU certification. QEMU was installed only inside the new task container, without a binfmt installation or host changes.

| Artifact | SHA-256 |
| --- | --- |
| `pixelmaster_0.1.0_amd64.deb` | `427372e827c529835de6b7ec7ed71ab3a77ce9ed7e30dcd4721d8b97aeeb50c2` |
| `pixelmaster-qt-linux-x86_64.tar.gz` | `d5d472b5337d0d8f781de069ee550514806dd48ce0e0fc2c72401aabde0eb51e` |
| `libraw25_0.22.2-1pm1_amd64.deb` | `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e` |

`qualification-summary.json`, `source-identity.json`, `freeze-comparison.json`, `aot-staging.json`, actual build/install logs, `installed-verification`, `installed-aot32.json`, `raw-export/result.json` and `SHA256SUMS` retain the checks. Source bytes retain their recorded HEAD-plus-diff identity even if the parent later commits them. This package qualification does not establish a complete no-AVX Qt/AI chain, physical old-CPU compatibility, all AI models, AMD or old GPU-driver support; the separate kernel/QEMU qualification retains its own scope. Models remain external and read-only.

## v43 final Debian 13 native package qualification

Result: **PASS** for Debian 13 amd64 native Qt, engine/AI C API and CPU release worker, a clean apt installation, the installed 96×64 chart/JPEG/PNG checks, installed AOT32 acceptance / AOT31 rejection, and the real full-size RAW Portraiture export. New artifacts are isolated in `build/debian-native/v43-trixie-final/release`; complete evidence is in `build/evidence/debian-qualification/v43-final`. Existing v41 and v42 artifacts were rehashed unchanged.

Source identity is HEAD `210fc1667c1335c5bbd9a135c22adc5eab287df0` plus the complete tracked binary diff SHA-256 `12896dd94a8dd96ab0c40a05c429c268c875838d6f97304fe0efe96ff6b574f6` and 11 explicit task additions. This is **not a pure-commit build**. `source-files.json` lists all 646 source file hashes (list SHA-256 `c2b64ea878819ce0eff3ab2d12fc837c7f738284391574c0c3c3536b1aac4680`). All 56 frozen inputs match, including builder `4506539a00c2c21d1c2f5d467c924051e32ec7f0d92efcdfeb90702ecddef746`, CMake `aee37203b331c911a990730a4cf4d5c33776982e823a521052f9491280ee03c9`, and portable authority `539ccb1d982431cca30bbec5f32626a17a6525a5d1f691b3ca447f222199b8fb`. The snapshot includes the v43 five-module CUDA register-limit correction and runtime override fallback sources; this Debian deliverable builds only the CPU backend. No models, ZIP archive, keys, build tree or private plaintext configuration were copied.

This target package follows the v43 CUDA register-limit correction. Its CPU graph and pixel code remain unchanged; this Debian CPU qualification does not measure the CUDA performance fix.

All native components were built in Debian 13 with GLIBC 2.41, Qt 6.8.2 and official LibRaw 0.22.2 headers. The unchanged Debian entry point built release engine/AI, the release Rust CPU worker and Qt. The strict formal CPU producer supplied its completed manifest and archive; the private copy preserves the manifest exactly. Preview/export objects were extracted with `ar p` from that same archive. The linked archive SHA-256 is `26278e48c273d23387dc0a2c5258c61c16609bb5fc3b79abff385c217b9403be`, target `x86-64-linux-sse41`; installed, staged and producer embedded identities match apart from their build-directory path.

The fresh `pm-debian-v43-final-install` container recorded its pristine inventory, installed the real `libraw25_0.22.2-1pm1_amd64.deb` first and then the application using apt, and passed `apt-get check`. `dpkg-shlibdeps` naturally generated `Depends: libraw25 (>= 0.22.2)`; there is no dependency override. Use the same two-package installation order documented for v41 above or `release/INSTALL-DEBIAN.txt`. The supplied LibRaw runtime SHA-256 remains `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e`.

Installed Qt loaded packaged engine/AI/ORT, exported a nonconstant 96×64 JPEG and PNG UI capture, and used a sealed-memfd CPU worker with executed-byte SHA `d107d27cca60f8b6076e217db6565a2df0d8b638279b63f56e366c5fb45b8441`. Independent base/adjusted exports differ; RGB mean absolute differences are `[19.09521484375, 19.538899739583332, 0.4788411458333333]`. A real socket/SCM_RIGHTS exchange with the installed worker accepted AOT32 and rejected AOT31 as stale.

Actual installed `DSC08947.ARW --portrait 0 85` export exited 0 in **64.76 seconds**, produced a nonconstant **4688×7028 JPEG**, and logged exactly one `Portraiture prepare 4688x7028 status=0 cached=1`. Product 30-second/5-second deadlines were preserved. JPEG SHA-256: `75b4d7b9005938c3f712af5db5989cd0a9a4a8b69036f81f5599130bb40b1aee`; decoded RGB SHA-256: `5eb1b5a0cd1cfa8a9e18c5831eb4fe2a86b543e808308c8c129baecd4017142f`. No crop or size workaround was applied.

An additional installed-worker check ran `qemu-x86_64 -cpu Penryn /opt/pixelmaster/bin/pm-halide-worker-cpu` directly: probe and embedded identity match native execution, a sealed nonconstant 2×2 f16 source produces exactly the same RGBA8 bytes as the native worker, AOT32 renders successfully, and AOT31 is rejected. The full worker child process is emulated. This establishes that bounded worker/RPC case; it does not claim an emulated Qt/AI application chain or physical old-CPU certification. QEMU was installed only inside the new task container, without a binfmt installation or host changes.

| Artifact | SHA-256 |
| --- | --- |
| `pixelmaster_0.1.0_amd64.deb` | `b0d1512b1f40cb30f26e20864df392ecf736d6444dc4434bc4d9e3f2d9cf67a1` |
| `pixelmaster-qt-linux-x86_64.tar.gz` | `321c53a7e63f9194a6a4f0fc06af67d4a9958767f049fbc117610d41eadd0578` |
| `libraw25_0.22.2-1pm1_amd64.deb` | `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e` |

`qualification-summary.json`, `source-identity.json`, `freeze-comparison.json`, `aot-staging.json`, actual build/install logs, `installed-verification`, `installed-aot32.json`, `raw-export/result.json` and `SHA256SUMS` retain the checks. Source bytes retain their recorded HEAD-plus-diff identity even if the parent later commits them. This package qualification does not establish a complete no-AVX Qt/AI chain, physical old-CPU compatibility, all AI models, AMD or old GPU-driver support; the separate kernel/QEMU qualification retains its own scope. Models remain external and read-only.

The independent 96×64 adjusted/base JPEG and decoded RGB hashes exactly match v42. The single full-size v42/v43 RAW exports are not byte-identical: decoded RGB mean absolute differences are `[0.000181715, 0.000161136, 0.000191700]` on the 0–255 scale, maximum differences `[5, 5, 7]`, with 13,703 of 98,841,792 channel values different (0.013864%). Qt, engine, AI and CPU archive bytes match their v42 counterparts; the cause of the small RAW difference was not isolated, and no cross-release RAW byte-identity claim is made. `v42-v43-raw-difference.json` retains the measurement.
