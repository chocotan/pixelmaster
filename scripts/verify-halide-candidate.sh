#!/usr/bin/env bash
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
unset PM_HALIDE_DEV_AOT_DIR

if [[ -z "${PM_HALIDE_ARCHIVE:-}" && -z "${PM_HALIDE_ROOT:-}" ]]; then
  echo "verify-halide-candidate requires PM_HALIDE_ARCHIVE or PM_HALIDE_ROOT" >&2
  exit 2
fi
if [[ -z "${PM_RAW_CORPUS:-}" || ! -d "$PM_RAW_CORPUS" ]]; then
  echo "verify-halide-candidate requires PM_RAW_CORPUS with at least 12 private Sony ARW files" >&2
  exit 2
fi

output_dir="${PM_HALIDE_U1_OUTPUT:-$PM_BUILD_ROOT/evidence/halide-u1}"
output_dir="$(pm_require_mutable_build_path PM_HALIDE_U1_OUTPUT "$output_dir")"
rm -rf "$output_dir"
mkdir -m 700 -p "$output_dir"
preflight_dir="$(mktemp -d "$PM_BUILD_TMP/halide-preflight.XXXXXX")"
cleanup() {
  rm -rf "$preflight_dir"
  find "$output_dir" -type f -name '*.rgbf32' -delete 2>/dev/null || true
}
trap cleanup EXIT INT TERM
scripts/build-halide-pipeline.sh --out "$preflight_dir"

cargo build --manifest-path src-tauri/Cargo.toml \
  -p pm-halide-worker --features halide-aot --release
cargo build --manifest-path src-tauri/Cargo.toml \
  -p pm-engine --bin halidecandidate --release

worker="$repo_root/src-tauri/target/release/pm-halide-worker"
candidate="$repo_root/src-tauri/target/release/halidecandidate"
build_dir="$(HL_GPU_DEVICE=0 "$worker" aot-build-dir)"
cmp "$preflight_dir/aot-build-manifest.txt" "$build_dir/aot-build-manifest.txt"

HL_GPU_DEVICE=0 "$candidate" \
  --worker "$worker" \
  --raw-corpus "$PM_RAW_CORPUS" \
  --output "$output_dir/candidate-report.json"

cp "$build_dir/aot-build-manifest.txt" "$output_dir/aot-build-manifest.txt"
cp "$build_dir/aot-build-attestation.txt" "$output_dir/aot-build-attestation.txt"
cp "$build_dir/Halide-LICENSE.txt" "$output_dir/Halide-LICENSE.txt"

if ldd "$worker" | grep -E 'libHalide|LLVM' >/dev/null; then
  echo "release worker dynamically links a forbidden compiler/JIT library" >&2
  exit 3
fi
nm -an "$worker" | grep 'halide_cuda_run' >/dev/null
if nm -an "$worker" | grep -E 'LLVMInitialize|halide_compile' >/dev/null; then
  echo "release worker contains forbidden compiler/JIT symbols" >&2
  exit 3
fi

if find "$output_dir" -type f -print0 | xargs -0 grep -IlF -- "$PM_RAW_CORPUS" | grep . >/dev/null; then
  echo "private RAW corpus path leaked into U1 evidence" >&2
  exit 3
fi
find "$output_dir" -type f -name '*.rgbf32' -print -quit | grep . >/dev/null && {
  echo "private intermediate pixels were not removed" >&2
  exit 3
}

git diff --check
printf 'Halide CUDA U1 candidate passed: %s\n' "$output_dir"
