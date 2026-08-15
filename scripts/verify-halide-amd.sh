#!/usr/bin/env bash
# Functionally qualify the OpenCL product worker on a real AMD GPU.
# Long-session and performance qualification are deliberately separate.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
unset PM_HALIDE_DEV_AOT_DIR
HALIDE_ROOT="${PM_HALIDE_ROOT:?PM_HALIDE_ROOT is required}"
EVIDENCE_DIR="${PM_HALIDE_AMD_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/amd-opencl}"
pm_require_build_path PM_HALIDE_ROOT "$HALIDE_ROOT" >/dev/null
EVIDENCE_DIR="$(pm_require_mutable_build_path PM_HALIDE_AMD_EVIDENCE_DIR "$EVIDENCE_DIR")"
[[ -d "$HALIDE_ROOT" && ! -L "$HALIDE_ROOT" ]] || { printf 'invalid Halide root\n' >&2; exit 2; }
install -d -m 700 "$EVIDENCE_DIR"
rm -f "$EVIDENCE_DIR"/*

export PM_HALIDE_ROOT="$(realpath -e "$HALIDE_ROOT")"
if [[ -n "${PM_HALIDE_SOURCE_ROOT:-}" ]]; then
  export PM_HALIDE_SOURCE_ROOT
fi
build_root="$(mktemp -d "$PM_BUILD_TMP/halide-amd-build.XXXXXX")"
cleanup() { rm -rf "$build_root"; }
trap cleanup EXIT
export CARGO_TARGET_DIR="$build_root/target"

# Rust compilation uses four jobs; qualified OpenCL AOT generation remains serial.
CARGO_BUILD_JOBS=4 PM_HALIDE_BUILD_JOBS=1 cargo build --manifest-path src-tauri/Cargo.toml \
  -p pm-halide-worker --no-default-features --features halide-opencl \
  --release --bin pm-halide-worker >"$EVIDENCE_DIR/build.log" 2>&1 || {
  tail -100 "$EVIDENCE_DIR/build.log" >&2
  exit 3
}
worker="$CARGO_TARGET_DIR/release/pm-halide-worker"
identity="$($worker aot-build-identity)"
aot_dir="$(jq -r '.aot_build_dir' <<<"$identity")"
manifest="$aot_dir/aot-build-manifest.txt"
archive="$aot_dir/cmake/libpm_halide_u1.a"
manifest_sha="$(sha256sum "$manifest" | awk '{print $1}')"
archive_sha="$(sha256sum "$archive" | awk '{print $1}')"
jq -e --arg manifest "$manifest_sha" --arg archive "$archive_sha" '
  .schema_version == 3 and
  .backend == "opencl" and
  .target_request == "host-opencl-cl_half" and
  .deterministic_manifest_sha256 == $manifest and
  .artifacts.linked_archive_sha256 == $archive
' <<<"$identity" >/dev/null

export HL_OCL_DEVICE_TYPE=gpu
set +e
python3 - "$worker" "$EVIDENCE_DIR/probe.json" "$EVIDENCE_DIR/probe.err" <<'PY'
import subprocess
import sys
worker, stdout_path, stderr_path = sys.argv[1:]
with open(stdout_path, "wb") as stdout, open(stderr_path, "wb") as stderr:
    try:
        completed = subprocess.run(
            [worker, "probe"], stdout=stdout, stderr=stderr, timeout=2, check=False
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(124)
if completed.returncode < 0:
    with open(stderr_path, "ab") as stderr:
        stderr.write(f"probe_signal={-completed.returncode}\n".encode())
    raise SystemExit(128 + -completed.returncode)
raise SystemExit(completed.returncode)
PY
probe_status=$?
set -e
if [[ "$probe_status" != 0 ]]; then
  cat "$EVIDENCE_DIR/probe.err" >&2
  printf 'AMD OpenCL product-level probe failed\n' >&2
  exit 4
fi
jq -e '
  .kind == "probe" and
  .identity.backend == "opencl" and
  .identity.halide_target == "host-opencl-cl_half" and
  .identity.device_type == "gpu" and
  (.identity.platform_vendor | test("AMD|Advanced Micro Devices"; "i")) and
  (.identity.device_vendor | test("AMD|Advanced Micro Devices"; "i"))
' "$EVIDENCE_DIR/probe.json" >/dev/null || {
  jq -r '.identity.name // "missing identity"' "$EVIDENCE_DIR/probe.json" >&2
  printf 'OpenCL identity is not an AMD GPU platform/device\n' >&2
  exit 4
}

PM_HALIDE_WORKER="$worker" cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-engine --release --test product_halide_smoke \
  -- --nocapture --test-threads=1 >"$EVIDENCE_DIR/product-smoke.log" 2>&1 || {
  tail -100 "$EVIDENCE_DIR/product-smoke.log" >&2
  exit 5
}
grep -Fq 'test result: ok. 4 passed; 0 failed' "$EVIDENCE_DIR/product-smoke.log"
ldd "$worker" >"$EVIDENCE_DIR/worker-ldd.txt"
! grep -Eiq 'libHalide|LLVM|wgpu|pollster|vulkan' "$EVIDENCE_DIR/worker-ldd.txt"
install -m 600 "$manifest" "$EVIDENCE_DIR/aot-build-manifest-opencl.txt"
printf '%s\n' "$identity" >"$EVIDENCE_DIR/aot-build-identity.json"
worker_sha="$(sha256sum "$worker" | awk '{print $1}')"
device_identity="$(jq -r '[.identity.platform_vendor, .identity.name, .identity.device_vendor] | join(" | ")' "$EVIDENCE_DIR/probe.json")"
{
  printf 'AMD_OPENCL_FUNCTIONAL_PASS\n'
  printf 'head_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'worker_sha256=%s\n' "$worker_sha"
  printf 'manifest_sha256=%s\n' "$manifest_sha"
  printf 'archive_sha256=%s\n' "$archive_sha"
  printf 'target=host-opencl-cl_half\n'
  printf 'device_identity=%s\n' "$device_identity"
  printf 'product_smoke=PASS\n'
  printf 'selector_deadline_seconds=2\n'
  printf 'long_session=unqualified\n'
  printf 'performance_sla=unqualified\n'
} >"$EVIDENCE_DIR/gate-summary.txt"
chmod 600 "$EVIDENCE_DIR"/*
cleanup
trap - EXIT
printf 'AMD OpenCL functional gate passed (%s); long-session/performance remain unqualified\n' "$EVIDENCE_DIR"
