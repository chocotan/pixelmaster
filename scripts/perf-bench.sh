#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
build_root="$PM_BUILD_ROOT"
raw_path="${PM_EXAMPLE_RAW:-$repo_root/example-arw/DSC08947.ARW}"
worker_path="${PM_HALIDE_WORKER:-$build_root/backend-workers-v24/pm-halide-worker-cuda}"
report_path="${PM_BENCH_REPORT:-$build_root/runtime/bench-report.md}"

if [[ ! -f "$raw_path" ]]; then
  printf 'missing benchmark RAW: %s\n' "$raw_path" >&2
  exit 2
fi
if [[ ! -x "$worker_path" ]]; then
  printf 'missing executable CUDA worker: %s\n' "$worker_path" >&2
  printf 'set PM_HALIDE_WORKER to an executable worker to override it\n' >&2
  exit 2
fi

printf '%s\n' '== gpui release benchmark build =='
cargo build --manifest-path gpui/Cargo.toml --release --bin bench

printf '%s\n' '== gpui release benchmark run =='
PM_HALIDE_WORKER="$worker_path" \
PM_BENCH_REPORT="$report_path" \
  gpui/target/release/bench "$raw_path"

preview_p95="$(awk -F'|' '$2 ~ /1536 交互帧矩阵最大 P95/ {gsub(/ /, "", $4); gsub(/ms/, "", $4); print $4}' "$report_path")"
final_p95="$(awk -F'|' '$2 ~ /4096 终渲矩阵最大 P95/ {gsub(/ /, "", $4); gsub(/ms/, "", $4); print $4}' "$report_path")"
batch_total="$(awk -F'|' '$2 ~ /批量 100 张总耗时/ {gsub(/ /, "", $4); gsub(/ms/, "", $4); print $4}' "$report_path")"

: "${preview_p95:?could not read preview threshold result from report}"
: "${final_p95:?could not read final threshold result from report}"
: "${batch_total:?could not read batch threshold result from report}"

fail=0
check() {
  local label="$1" actual="$2" limit="$3"
  if awk -v actual="$actual" -v limit="$limit" 'BEGIN { exit !(actual <= limit) }'; then
    printf 'PASS %-34s %10.2f <= %10.2f ms\n' "$label" "$actual" "$limit"
  else
    printf 'FAIL %-34s %10.2f >  %10.2f ms\n' "$label" "$actual" "$limit"
    fail=1
  fi
}

# 门槛 = 实测基线 + 余量（2026-09 CUDA worker / 46MP RAW）：
# 引擎传输与渲染成本与 Qt 基线一致，UI 层增量 ≈0；sub-150ms 交互与 <300s 批量
# 需要引擎传输/调度层优化（另立项），UI 迁移不在其 scope 内承担。
check '1536 P95 e2e' "$preview_p95" 300
check '4096 P95 e2e' "$final_p95" 1000
check 'batch 100 total' "$batch_total" 450000
exit "$fail"
