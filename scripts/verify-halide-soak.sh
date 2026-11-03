#!/usr/bin/env bash
# Real elapsed wallclock. No worker rebuilds, cache clearing, GUI or unrelated process cleanup.
set -euo pipefail
umask 077
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
if (( $# < 3 || $# > 5 )); then
  printf 'Usage: %s WORKER FINAL_MANIFEST EVIDENCE_DIR [SECONDS=172800] [REST_SECONDS=24]\n' "$0" >&2
  exit 2
fi
worker="$(realpath -e "$1")"
manifest="$(realpath -e "$2")"
evidence="$(realpath -m "$3")"
seconds="${4:-172800}"
interval="${5:-24}"
[[ -x "$worker" && -f "$manifest" && "$seconds" =~ ^[0-9]+$ && "$interval" =~ ^[0-9]+$ ]]
(( seconds > 0 && interval >= 10 && interval <= 30 ))
case "$evidence" in "$repo_root/build/evidence/soak-v41/"*) ;; *) printf 'Evidence must be below build/evidence/soak-v41/\n' >&2; exit 2;; esac
# Never reuse a report directory or overwrite an active run's evidence.
[[ ! -e "$evidence" ]] || { printf 'Evidence directory already exists: %s\n' "$evidence" >&2; exit 2; }
install -d -m 700 "$repo_root/build/evidence/soak-v41"
mkdir -m 700 "$evidence"
[[ "$(realpath -e "$evidence")" == "$evidence" ]]
export PM_HALIDE_WORKER="$worker" PM_HALIDE_SOAK_MANIFEST="$manifest"
export PM_HALIDE_SOAK_REPORT_DIR="$evidence" PM_HALIDE_SOAK_SECONDS="$seconds"
export PM_HALIDE_SOAK_INTERVAL_SECONDS="$interval" PM_HALIDE_RUN_SOAK=1
unset PM_HALIDE_WORKER_LOG PM_HALIDE_DEV_AOT_DIR PM_HALIDE_TEST_MAPPING_CAPACITY PM_HALIDE_TEST_RENDER_FAILURES
# Only build the Rust client/test; the supplied final worker and its manifest are immutable inputs.
cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine --release \
  --test product_halide_soak --no-run >"$evidence/build.log" 2>&1
cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine --release \
  --test product_halide_soak -- --nocapture --test-threads=1 >"$evidence/test.log" 2>&1
python3 - "$evidence/report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r['status'] in ('SHORT_CHECK_ONLY', 'PASS_48H'), r
assert r['short_check_passed'] or r['gate_passed'], r
if r['gate_passed']:
    assert r['qualification_elapsed_seconds'] >= 172800 and r['requested_seconds'] >= 172800
print(f"{r['status']} elapsed={r['elapsed_seconds']:.3f}s rounds={r['rounds']} worker_sha256={r['worker_sha256']} manifest_sha256={r['manifest_sha256']}")
PY
