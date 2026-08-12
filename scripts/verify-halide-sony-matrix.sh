#!/usr/bin/env bash
# U8 Sony visual/performance matrix on the Halide-only product path.
# Private corpus paths never enter evidence; only SHA-256 digests are recorded.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

HALIDE_ROOT="${PM_HALIDE_ROOT:?PM_HALIDE_ROOT is required}"
AOT_BUILD_DIR="${PM_HALIDE_AOT_BUILD_DIR:?PM_HALIDE_AOT_BUILD_DIR is required}"
RAW_CORPUS="${PM_RAW_CORPUS:?PM_RAW_CORPUS is required (directory of private Sony ARW files)}"
WORKER="${PM_HALIDE_WORKER:-$repo_root/src-tauri/target/release/pm-halide-worker}"
TONECHECK="${PM_TONECHECK_BIN:-$repo_root/src-tauri/target/release/tonecheck}"
EVIDENCE_DIR="${PM_HALIDE_U8_SONY_EVIDENCE_DIR:-/tmp/pixelmaster-u8-sony-matrix}"
QUAL_RAW="${PM_HALIDE_U8_QUAL_RAW:-}"

case "$HALIDE_ROOT" in /tmp/*) ;; *)
  printf 'PM_HALIDE_ROOT must stay under /tmp\n' >&2
  exit 1
  ;;
esac
case "$AOT_BUILD_DIR" in /tmp/*) ;; *)
  printf 'PM_HALIDE_AOT_BUILD_DIR must stay under /tmp\n' >&2
  exit 1
  ;;
esac
case "$EVIDENCE_DIR" in /tmp/*) ;; *)
  printf 'PM_HALIDE_U8_SONY_EVIDENCE_DIR must stay under /tmp\n' >&2
  exit 1
  ;;
esac

if [[ ! -d "$RAW_CORPUS" ]]; then
  printf 'PM_RAW_CORPUS is not a directory: %s\n' "$RAW_CORPUS" >&2
  exit 1
fi
if [[ ! -x "$WORKER" ]]; then
  printf 'worker missing/not executable: %s\n' "$WORKER" >&2
  exit 1
fi
if [[ ! -x "$TONECHECK" ]]; then
  printf 'tonecheck missing/not executable: %s\n' "$TONECHECK" >&2
  exit 1
fi
if [[ ! -f "$AOT_BUILD_DIR/aot-build-manifest.txt" ]]; then
  printf 'AOT manifest missing under %s\n' "$AOT_BUILD_DIR" >&2
  exit 1
fi

if [[ -L "$EVIDENCE_DIR" ]]; then
  printf 'refusing symlinked evidence directory: %s\n' "$EVIDENCE_DIR" >&2
  exit 1
fi
EVIDENCE_DIR="$(realpath -m "$EVIDENCE_DIR")"
case "$EVIDENCE_DIR" in /tmp/?*) ;; *)
  printf 'PM_HALIDE_U8_SONY_EVIDENCE_DIR must resolve below /tmp\n' >&2
  exit 1
  ;;
esac

if [[ -L "$EVIDENCE_DIR" ]]; then
  printf 'refusing symlinked evidence directory: %s\n' "$EVIDENCE_DIR" >&2
  exit 1
fi
rm -rf "$EVIDENCE_DIR"
install -d -m 700 "$EVIDENCE_DIR"
[[ -n "$QUAL_RAW" ]] || {
  printf 'PM_HALIDE_U8_QUAL_RAW is required for the exact 4096x6141 qualification\n' >&2
  exit 1
}
: >"$EVIDENCE_DIR/gate.log"
chmod 600 "$EVIDENCE_DIR/gate.log"

log() {
  printf '%s\n' "$*" | tee -a "$EVIDENCE_DIR/gate.log" >/dev/null
  printf '%s\n' "$*"
}

fail() {
  printf 'FAIL: %s\n' "$*" | tee -a "$EVIDENCE_DIR/gate.log" >&2
  exit 1
}

mapfile -t raw_files < <(find -L "$RAW_CORPUS" -maxdepth 1 -type f \( -iname '*.arw' -o -iname '*.ARW' \) | sort)
if ((${#raw_files[@]} < 12)); then
  fail "Sony matrix requires at least 12 ARW files; found ${#raw_files[@]}"
fi
raw_files=("${raw_files[@]:0:12}")

worker_sha="$(sha256sum "$WORKER" | awk '{print $1}')"
tonecheck_sha="$(sha256sum "$TONECHECK" | awk '{print $1}')"
manifest_sha="$(sha256sum "$AOT_BUILD_DIR/aot-build-manifest.txt" | awk '{print $1}')"
{
  printf 'worker_sha256=%s\n' "$worker_sha"
  printf 'tonecheck_sha256=%s\n' "$tonecheck_sha"
  printf 'aot_manifest_sha256=%s\n' "$manifest_sha"
  printf 'aot_build_dir=%s\n' "$AOT_BUILD_DIR"
  printf 'matrix_count=%s\n' "${#raw_files[@]}"
} >"$EVIDENCE_DIR/identities.txt"
chmod 600 "$EVIDENCE_DIR/identities.txt"
log "[u8-sony] worker=$worker_sha tonecheck=$tonecheck_sha files=${#raw_files[@]}"

export PM_HALIDE_WORKER="$WORKER"
export PM_HALIDE_ROOT="$HALIDE_ROOT"
export PM_HALIDE_CANONICAL_AOT_DIR="$AOT_BUILD_DIR"
export PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR"
if [[ -n "${PM_HALIDE_SOURCE_ROOT:-}" ]]; then
  export PM_HALIDE_SOURCE_ROOT
fi

matrix_tsv="$EVIDENCE_DIR/matrix.tsv"
{
  printf 'index\tinput_sha256\twidth\theight\tp95_ms\tgate\tcontact_sha256\n'
} >"$matrix_tsv"
chmod 600 "$matrix_tsv"

idx=0
for raw in "${raw_files[@]}"; do
  idx=$((idx + 1))
  input_sha="$(sha256sum "$raw" | awk '{print $1}')"
  out="$EVIDENCE_DIR/matrix-$(printf '%02d' "$idx")"
  install -d -m 700 "$out"
  log "[u8-sony] matrix $idx/12 input_sha256=$input_sha"
  if ! PM_TONECHECK_WIDTH=512 PM_TONECHECK_SAVE_FRAMES=1 \
    "$TONECHECK" "$raw" "$out" >"$out/tonecheck.log" 2>&1; then
    tail -80 "$out/tonecheck.log" >&2
    fail "tonecheck failed for matrix index $idx"
  fi
  chmod 600 "$out/tonecheck.log" 2>/dev/null || true
  find "$out" -type f -exec chmod 600 {} +
  # Extract nearest-rank p95 from log or report if present.
  p95=""
  if [[ -f "$out/performance-report.json" ]]; then
    p95="$(python3 - "$out/performance-report.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
m=r.get("measurement", r)
print(m.get("measured_total_p95_ms",""))
PY
)"
  fi
  if [[ -z "$p95" && -f "$out/manifest.tsv" ]]; then
    p95="$(python3 - "$out/manifest.tsv" <<'PY'
import sys
vals=[]
for line in open(sys.argv[1]):
    if line.startswith('#') or line.startswith('index'):
        continue
    parts=line.rstrip('\n').split('\t')
    if len(parts)>=10:
        try: vals.append(float(parts[9]))
        except: pass
if not vals:
    print('')
else:
    vals=sorted(vals)
    # nearest-rank p95 for n=24 is rank 23 (1-based) => index 22
    k=max(0, min(len(vals)-1, int(round(0.95*len(vals)))-1))
    print(vals[k])
PY
)"
  fi
  contact_sha=""
  if [[ -f "$out/contact-sheet.png" ]]; then
    contact_sha="$(sha256sum "$out/contact-sheet.png" | awk '{print $1}')"
  fi
  # Dimensions from log
  wh="$(rg -o 'rendering [0-9]+x[0-9]+|[0-9]+x[0-9]+ = |preview [0-9]+x[0-9]+' "$out/tonecheck.log" | head -1 || true)"
  width=""; height=""
  if [[ -f "$out/performance-report.json" ]]; then
    read -r width height < <(python3 - "$out/performance-report.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
m=r.get("measurement", r)
print(m.get("width",""), m.get("height",""))
PY
)
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$idx" "$input_sha" "${width:-}" "${height:-}" "${p95:-}" "diagnostic" "${contact_sha:-}" \
    >>"$matrix_tsv"
  # Fail closed on empty contact sheet for visual matrix.
  [[ -n "$contact_sha" ]] || fail "missing contact sheet for matrix index $idx"
done

# Exact qualifying 25MP preview is mandatory for a U8 Sony PASS.
[[ -f "$QUAL_RAW" ]] || fail "PM_HALIDE_U8_QUAL_RAW missing"
qual_sha="$(sha256sum "$QUAL_RAW" | awk '{print $1}')"
qual_out="$EVIDENCE_DIR/qualification-4096"
install -d -m 700 "$qual_out"
log "[u8-sony] 4096 qualification input_sha256=$qual_sha"
if ! PM_TONECHECK_WIDTH=4096 PM_TONECHECK_SAVE_FRAMES=0 \
  "$TONECHECK" "$QUAL_RAW" "$qual_out" >"$qual_out/tonecheck.log" 2>&1; then
  tail -120 "$qual_out/tonecheck.log" >&2
  fail "4096 qualification tonecheck failed"
fi
find "$qual_out" -type f -exec chmod 600 {} +
[[ -f "$qual_out/performance-report.json" ]] || fail "qualification missing performance-report.json"
python3 - "$qual_out/performance-report.json" "$EVIDENCE_DIR/qualification-summary.txt" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
m=r.get("measurement", r)
out=sys.argv[2]
p95=float(m["measured_total_p95_ms"])
w=int(m["width"]); h=int(m["height"])
budget=m.get("maximum_total_p95_budget_ms")
gate=m.get("gate_passed")
pixels=int(m.get("pixels", w*h))
lines=[
  f"width={w}",
  f"height={h}",
  f"pixels={pixels}",
  f"measured_total_p95_ms={p95}",
  f"budget_ms={budget}",
  f"gate_passed={gate}",
  f"warmup_count={m.get('warmup_count')}",
  f"measured_sample_count={m.get('measured_sample_count')}",
]
open(out,"w").write("\n".join(lines)+"\n")
if (w, h) != (4096, 6141) or pixels != 25153536 or pixels != w * h:
    raise SystemExit(f"unexpected qualification extent {w}x{h} pixels={pixels}")
if budget is None:
    raise SystemExit("qualification budget missing")
if p95 > float(budget):
    raise SystemExit(f"p95 {p95} exceeds budget {budget}")
if gate is not True:
    raise SystemExit(f"gate_passed is {gate}")
print(f"qualification PASS p95={p95}ms budget={budget}ms {w}x{h}")
PY
chmod 600 "$EVIDENCE_DIR/qualification-summary.txt"
log "[u8-sony] $(tr '\n' ' ' <"$EVIDENCE_DIR/qualification-summary.txt")"

# Privacy: no private corpus path or RAW filenames in primary reports.
if find "$EVIDENCE_DIR" -type f \( -name '*.txt' -o -name '*.tsv' -o -name '*.json' -o -name '*.log' \) -print0 \
  | xargs -0 grep -IlF -- "$RAW_CORPUS" 2>/dev/null | grep . >/dev/null; then
  fail "private corpus path leaked into Sony matrix evidence"
fi
if find "$EVIDENCE_DIR" -type f \( -name 'performance-report.json' -o -name 'matrix.tsv' -o -name 'identities.txt' -o -name 'qualification-summary.txt' \) -print0 \
  | xargs -0 grep -IE -- '\.ARW|\.arw' 2>/dev/null | grep . >/dev/null; then
  fail "private RAW filename leaked into primary Sony matrix evidence"
fi

{
  printf 'U8_SONY_MATRIX_PASS\n'
  printf 'head_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'matrix_count=%s\n' "${#raw_files[@]}"
  printf 'worker_sha256=%s\n' "$worker_sha"
  printf 'tonecheck_sha256=%s\n' "$tonecheck_sha"
  printf 'aot_manifest_sha256=%s\n' "$manifest_sha"
  printf 'aot_build_dir=%s\n' "$AOT_BUILD_DIR"
  cat "$EVIDENCE_DIR/qualification-summary.txt"
} >"$EVIDENCE_DIR/gate-summary.txt"
chmod 600 "$EVIDENCE_DIR/gate-summary.txt"
log "[u8-sony] all Sony matrix gates passed"
printf '%s\n' "Halide U8 Sony visual/performance matrix passed ($EVIDENCE_DIR)"
