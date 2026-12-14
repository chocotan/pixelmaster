#!/usr/bin/env bash
# Build and package PixelMaster Studio (DMG, desktop ZIP, and headless CLI tarball) on macOS.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

version=""
require_valid_version=0
bundle_models=0
model_repo="${HF_MODEL_REPO:-chocotan2026/pixelmaster}"
arch=""
rust_target=""
install_native_deps=0
skip_install_deps=0
skip_checks=0
keep_manifest_edits=0

usage() {
  cat <<'EOF'
Usage: scripts/package-macos.sh [options]
  --version <tag>            Release tag/version override (e.g. v0.1.3)
  --require-valid-version    Fail if --version is empty or invalid semver
  --bundle-models            Stage approved AI models from HF and verify before packaging
  --model-repo <repo>        HF model repo ID (default: chocotan2026/pixelmaster)
  --arch <arm64|x64>         Target macOS arch (default: host uname -m)
  --rust-target <triple>     Cargo target triple (default matches --arch)
  --install-native-deps      Install missing Homebrew deps (libraw, jpeg-turbo, llvm, pkg-config)
  --skip-install-deps        Skip pnpm install --frozen-lockfile
  --skip-checks              Skip pnpm typecheck and unit tests
  --keep-manifest-edits      Leave package.json / electron/package.json changes on disk
  -h, --help                 Show this help
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --version) version="${2:?missing value for --version}"; shift 2 ;;
    --require-valid-version) require_valid_version=1; shift ;;
    --bundle-models) bundle_models=1; shift ;;
    --model-repo) model_repo="${2:?missing value for --model-repo}"; shift 2 ;;
    --arch) arch="${2:?missing value for --arch}"; shift 2 ;;
    --rust-target) rust_target="${2:?missing value for --rust-target}"; shift 2 ;;
    --install-native-deps) install_native_deps=1; shift ;;
    --skip-install-deps) skip_install_deps=1; shift ;;
    --skip-checks) skip_checks=1; shift ;;
    --keep-manifest-edits) keep_manifest_edits=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  printf 'scripts/package-macos.sh must run on macOS (detected %s)\n' "$(uname -s)" >&2
  exit 1
fi

if [[ -z "$arch" ]]; then
  case "$(uname -m)" in
    arm64) arch="arm64" ;;
    x86_64) arch="x64" ;;
    *) printf 'Unsupported macOS architecture: %s\n' "$(uname -m)" >&2; exit 1 ;;
  esac
fi

if [[ -z "$rust_target" ]]; then
  case "$arch" in
    arm64) rust_target="aarch64-apple-darwin" ;;
    x64) rust_target="x86_64-apple-darwin" ;;
    *) printf 'Unsupported --arch: %s (expected arm64 or x64)\n' "$arch" >&2; exit 1 ;;
  esac
fi

python_bin="$(command -v python3 || command -v python || true)"
if [[ -z "$python_bin" ]]; then
  printf 'python3 is required for macOS packaging.\n' >&2
  exit 1
fi

for tool in cargo node pnpm; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'Required build tool "%s" not found in PATH.\n' "$tool" >&2
    exit 1
  fi
done

if command -v brew >/dev/null 2>&1; then
  missing_pkgs=()
  for formula in libraw jpeg-turbo llvm pkg-config; do
    if ! brew list --formula "$formula" >/dev/null 2>&1; then
      missing_pkgs+=("$formula")
    fi
  done
  if (( ${#missing_pkgs[@]} > 0 )); then
    if (( install_native_deps )); then
      printf '==> Installing missing Homebrew packages: %s\n' "${missing_pkgs[*]}"
      brew install "${missing_pkgs[@]}"
    else
      printf 'Missing Homebrew packages (%s). Run "brew install %s" or pass --install-native-deps.\n' \
        "${missing_pkgs[*]}" "${missing_pkgs[*]}" >&2
      exit 1
    fi
  fi

  export LIBCLANG_PATH="${LIBCLANG_PATH:-$(brew --prefix llvm)/lib}"
  export LIBRAW_DIR="${LIBRAW_DIR:-$(brew --prefix libraw)}"
  jpeg_pc="$(brew --prefix jpeg-turbo)/lib/pkgconfig"
  if [[ ":${PKG_CONFIG_PATH:-}:" != *":$jpeg_pc:"* ]]; then
    export PKG_CONFIG_PATH="$jpeg_pc${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
  fi
fi

export TURBOJPEG_SOURCE="${TURBOJPEG_SOURCE:-pkg-config}"

if command -v rustup >/dev/null 2>&1; then
  if ! rustup target list --installed | grep -qx "$rust_target"; then
    printf '==> Adding Rust target %s\n' "$rust_target"
    rustup target add "$rust_target"
  fi
fi

mkdir -p "$repo_root/ml/build"
backup_dir="$(mktemp -d "$repo_root/ml/build/.pkg-backup.XXXXXXXX")"
cleanup() {
  local restore_dir="$backup_dir"
  if (( keep_manifest_edits )); then
    restore_dir="$backup_dir/bundle"
  fi
  if [[ -d "$restore_dir" ]]; then
    "$python_bin" "$repo_root/scripts/prepare_release_bundle.py" --restore-dir "$restore_dir" || {
      printf 'Manifest restore failed, backups kept in %s\n' "$backup_dir" >&2
      exit 1
    }
  fi
  rm -rf "$backup_dir"
}
trap cleanup EXIT

cd "$repo_root"

prep_args=(
  "$repo_root/scripts/prepare_release_bundle.py"
  "--backup-dir" "$backup_dir"
  "--print-version"
)
if [[ -n "$version" ]]; then
  prep_args+=("--sync-version" "$version")
fi
if (( require_valid_version )); then
  prep_args+=("--require-valid-version")
fi
if [[ -n "${GITHUB_ENV:-}" ]]; then
  prep_args+=("--github-env" "$GITHUB_ENV")
fi

printf '==> Preparing release metadata (bundle_models=%d)\n' "$bundle_models"
release_version="$("$python_bin" "${prep_args[@]}")"
printf '    Release version: %s\n' "$release_version"

native_dir="$repo_root/electron/native"
release_dir="$repo_root/electron/release"
target_root="${CARGO_TARGET_DIR:-$repo_root/rust/target}"
bin_dir="$target_root/$rust_target/release"

rm -rf "$release_dir"
if [[ -d "$native_dir" ]]; then
  find "$native_dir" -maxdepth 1 -type f \( \
    -name '*.node' -o -name '*.dylib' -o -name '*.so' -o -name '*.so.*' -o -name '*.dll' \
  \) -delete
fi

printf '==> Building Rust N-API addon, headless CLI and C API (%s)\n' "$rust_target"
cargo build --locked --release --manifest-path rust/Cargo.toml --target "$rust_target" -p pm-napi -p pm-sdk-cli -p pm-sdk-capi

printf '==> Copying native addon\n'
CARGO_BUILD_TARGET="$rust_target" node electron/scripts/copy-napi.cjs

printf '==> Bundling ONNX Runtime alongside native addon\n'
"$python_bin" scripts/fetch-ort-runtime.py --platform macos --out electron/native

printf '==> Bundling Homebrew dylibs for pm_napi.node and libonnxruntime.dylib\n'
"$python_bin" scripts/bundle-native-deps.py --platform macos --binary electron/native/pm_napi.node --out electron/native
"$python_bin" scripts/bundle-native-deps.py --platform macos --binary electron/native/libonnxruntime.dylib --out electron/native

if (( ! skip_install_deps )); then
  printf '==> Installing Electron dependencies\n'
  pnpm --dir electron install --frozen-lockfile
fi

if (( ! skip_checks )); then
  printf '==> Typechecking and testing Electron\n'
  pnpm --dir electron run typecheck
  pnpm --dir electron run test
fi

printf '==> Building Electron UI\n'
pnpm --dir electron run build

if (( bundle_models )); then
  "$python_bin" scripts/prepare_release_bundle.py --backup-dir "$backup_dir/bundle" \
    --bundle-models --model-repo "$model_repo"
fi

printf '==> Packaging macOS app and DMG (--mac --%s)\n' "$arch"
(
  cd "$repo_root/electron"
  if [[ -n "${CSC_LINK:-}" && -n "${CSC_KEY_PASSWORD:-}" ]]; then
    CSC_IDENTITY_AUTO_DISCOVERY=true npx --yes electron-builder@25 --mac "--$arch" --publish never
  else
    unset CSC_LINK CSC_KEY_PASSWORD || true
    printf 'Building unsigned macOS app (no Developer ID credentials); native dylibs use local ad-hoc signatures only.\n'
    CSC_IDENTITY_AUTO_DISCOVERY=false npx --yes electron-builder@25 --mac "--$arch" --config.mac.identity=null --config.mac.notarize=false --publish never
  fi
)

cli_stage="$release_dir/cli"
cli_tar="$release_dir/PixelMaster-CLI-${release_version}-macos-${arch}.tar.gz"
mkdir -p "$cli_stage"

cp "$bin_dir/pixelmaster" "$cli_stage/"
cp "$native_dir"/*.dylib "$cli_stage/"
"$python_bin" scripts/bundle-native-deps.py \
  --platform macos \
  --binary "$cli_stage/pixelmaster" \
  --out "$cli_stage"
tar -czf "$cli_tar" -C "$cli_stage" .
rm -rf "$cli_stage"

shopt -s nullglob
dmgs=("$release_dir"/*.dmg)
zips=("$release_dir"/*.zip)
shopt -u nullglob

if (( ${#dmgs[@]} == 0 )); then
  printf 'Missing .dmg artifact in %s\n' "$release_dir" >&2
  exit 1
fi
if (( ${#zips[@]} == 0 )); then
  printf 'Missing desktop .zip artifact in %s\n' "$release_dir" >&2
  exit 1
fi
if [[ ! -f "$cli_tar" ]]; then
  printf 'Missing headless CLI archive: %s\n' "$cli_tar" >&2
  exit 1
fi

printf '==> macOS packaging complete. Artifacts in %s:\n' "$release_dir"
ls -lh "$release_dir"
