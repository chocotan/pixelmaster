#!/usr/bin/env bash
# Stage a feature-on Halide worker and its release notices for Tauri bundling.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
worker="${1:?usage: stage-halide-bundle.sh WORKER AOT_BUILD_DIR}"
aot_build_dir="${2:?usage: stage-halide-bundle.sh WORKER AOT_BUILD_DIR}"

[[ -f "$worker" && -x "$worker" && ! -L "$worker" ]] || {
  printf 'bundle worker must be an executable regular file\n' >&2
  exit 1
}
[[ -d "$aot_build_dir" && ! -L "$aot_build_dir" ]] || {
  printf 'AOT build directory must be a real directory\n' >&2
  exit 1
}
aot_build_dir="$(realpath -e "$aot_build_dir")"
manifest="$aot_build_dir/aot-build-manifest.txt"
archive="$aot_build_dir/cmake/libpm_halide_u1.a"
license="$aot_build_dir/Halide-LICENSE.txt"
for file in "$manifest" "$archive" "$license"; do
  [[ -f "$file" && ! -L "$file" ]] || {
    printf 'required bundle authority is missing: %s\n' "${file##*/}" >&2
    exit 1
  }
done

identity="$($worker aot-build-identity)"
manifest_sha="$(sha256sum "$manifest" | awk '{print $1}')"
archive_sha="$(sha256sum "$archive" | awk '{print $1}')"
jq -e --arg manifest "$manifest_sha" --arg archive "$archive_sha" '
  .schema_version == 2 and
  .deterministic_manifest_sha256 == $manifest and
  .artifacts.linked_archive_sha256 == $archive
' <<<"$identity" >/dev/null

target_triple="$(rustc -vV | awk '$1 == "host:" { value = $2 } END { print value }')"
[[ -n "$target_triple" && "$target_triple" != */* ]] || {
  printf 'failed to resolve the Rust host target triple\n' >&2
  exit 1
}

binary_dir="$repo_root/src-tauri/binaries"
resource_dir="$repo_root/src-tauri/bundle/halide"
install -d -m 700 "$binary_dir" "$resource_dir"
staged_worker="$binary_dir/pm-halide-worker-$target_triple"
worker_tmp="$(mktemp "$binary_dir/.pm-halide-worker.XXXXXX")"
manifest_tmp="$(mktemp "$resource_dir/.aot-build-manifest.XXXXXX")"
license_tmp="$(mktemp "$resource_dir/.Halide-LICENSE.XXXXXX")"
cleanup() {
  rm -f "$worker_tmp" "$manifest_tmp" "$license_tmp"
}
trap cleanup EXIT
install -m 755 "$worker" "$worker_tmp"
install -m 644 "$manifest" "$manifest_tmp"
install -m 644 "$license" "$license_tmp"
[[ "$(sha256sum "$worker_tmp" | awk '{print $1}')" == "$(sha256sum "$worker" | awk '{print $1}')" ]]
[[ "$(sha256sum "$manifest_tmp" | awk '{print $1}')" == "$manifest_sha" ]]
mv -f "$worker_tmp" "$staged_worker"
mv -f "$manifest_tmp" "$resource_dir/aot-build-manifest.txt"
mv -f "$license_tmp" "$resource_dir/Halide-LICENSE.txt"
trap - EXIT

printf 'target_triple=%s\n' "$target_triple"
printf 'worker_sha256=%s\n' "$(sha256sum "$staged_worker" | awk '{print $1}')"
printf 'aot_manifest_sha256=%s\n' "$manifest_sha"
printf 'linked_archive_sha256=%s\n' "$archive_sha"
