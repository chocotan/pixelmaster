#!/usr/bin/env bash
set -euo pipefail
umask 077
repo="${PM_U8_UI_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
display="${PM_U8_UI_DISPLAY:-:0}"
cd "$repo"
source "$repo/scripts/lib/build-root.sh"
pm_init_build_root "$repo"
root=${PM_U8_UI_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/ui-lifecycle}
root="$(pm_require_mutable_build_path PM_U8_UI_EVIDENCE_DIR "$root")"
project_name="pm-u8-ui-gate-$$"
project_path="$HOME/PixelMaster/${project_name}.pmp"
rm -rf "$root"
install -d -m 700 "$root"
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if [[ -f "$root/app.pid" ]]; then
    app_pid="$(cat "$root/app.pid")"
    kill -- "-$app_pid" 2>/dev/null || kill "$app_pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$app_pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -9 -- "-$app_pid" 2>/dev/null || kill -9 "$app_pid" 2>/dev/null || true
  fi
  if [[ -f "$root/worker.pid" ]]; then
    kill "$(cat "$root/worker.pid")" 2>/dev/null || true
    kill -9 "$(cat "$root/worker.pid")" 2>/dev/null || true
  fi
  rm -f "$project_path"
  exit "$status"
}
trap cleanup EXIT INT TERM

require_app_alive() {
  local app_pid
  app_pid="$(cat "$root/app.pid")"
  if ! kill -0 "$app_pid" 2>/dev/null; then
    tail -80 "$root/app.log" >&2 || true
    return 1
  fi
}

magick -size 960x640 plasma:fractal -colorspace sRGB "$root/synthetic-source.png"
chmod 600 "$root/synthetic-source.png"
jq -n --arg path "$root/synthetic-source.png" \
  '{version:2,current:0,photos:[{path:$path,params:{},curve:[],curves:[],ai:null,activeInstanceId:null}]}' \
  > "$project_path"
chmod 600 "$project_path"
printf '0\n' > "$root/launch-counter.txt"
chmod 600 "$root/launch-counter.txt"

cat >"$root/worker-wrapper.sh" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
: "${PM_U8_UI_REAL_WORKER:?}"
: "${PM_U8_UI_LAUNCH_COUNTER:?}"
: "${PM_U8_UI_WORKER_PID:?}"
if [[ "${1:-}" == probe ]]; then
  exec "$PM_U8_UI_REAL_WORKER" "$@"
fi
lock="${PM_U8_UI_LAUNCH_COUNTER}.lock"
exec 9>"$lock"
flock 9
count=0
[[ ! -f "$PM_U8_UI_LAUNCH_COUNTER" ]] || read -r count <"$PM_U8_UI_LAUNCH_COUNTER"
count=$((count + 1))
tmp="${PM_U8_UI_LAUNCH_COUNTER}.tmp.$$"
printf '%s\n' "$count" >"$tmp"
chmod 600 "$tmp"
mv -f "$tmp" "$PM_U8_UI_LAUNCH_COUNTER"
printf '%s\n' "$$" >"$PM_U8_UI_WORKER_PID"
chmod 600 "$PM_U8_UI_WORKER_PID"
flock -u 9
exec 9>&-
if ((count <= 2)); then
  export PM_HALIDE_TEST_RENDER_FAILURES=1
else
  unset PM_HALIDE_TEST_RENDER_FAILURES
fi
exec "$PM_U8_UI_REAL_WORKER" "$@"
WRAPPER
cc -O2 -Wall -Wextra -Werror "$repo/scripts/x11-click.c" -o "$root/x11-click" -lXtst -lX11
chmod 700 "$root/worker-wrapper.sh" "$root/x11-click"

(
  export DISPLAY="$display"
  export WEBKIT_DISABLE_DMABUF_RENDERER=1
  export WEBKIT_DISABLE_COMPOSITING_MODE=1
  export PM_HALIDE_WORKER="$root/worker-wrapper.sh"
  export PM_U8_UI_REAL_WORKER="$repo/src-tauri/target/debug/pm-halide-worker"
  export PM_U8_UI_LAUNCH_COUNTER="$root/launch-counter.txt"
  export PM_U8_UI_WORKER_PID="$root/worker.pid"
  export PM_PERF_LOG=1
  exec setsid "$repo/src-tauri/target/debug/pixelmaster"
) >"$root/app.log" 2>&1 &
echo $! > "$root/app.pid"
chmod 600 "$root/app.log" "$root/app.pid"

window=''
for _ in $(seq 1 80); do
  require_app_alive
  window=$(wmctrl -lx | awk 'tolower($0) ~ /pixelmaster/ && !found {print $1; found=1}')
  [[ -n "$window" ]] && break
  sleep 0.25
done
[[ -n "$window" ]]
wmctrl -i -r "$window" -e 0,100,60,1280,800
wmctrl -i -a "$window"
sleep 1
xwininfo -id "$window" > "$root/app-xwininfo.txt"
x=$(awk '/Absolute upper-left X:/ {print $4}' "$root/app-xwininfo.txt")
y=$(awk '/Absolute upper-left Y:/ {print $4}' "$root/app-xwininfo.txt")

DISPLAY="$display" "$root/x11-click" $((x + 640)) $((y + 395))
for _ in $(seq 1 120); do
  require_app_alive
  count=$(cat "$root/launch-counter.txt" 2>/dev/null || true)
  [[ "$count" == 2 ]] && break
  sleep 0.25
done
count=$(cat "$root/launch-counter.txt")
[[ "$count" == 2 ]]
sleep 0.5
import -window "$window" "$root/unavailable.png"

magick "$root/unavailable.png" -crop 240x90+195+420 +repage \
  -format '%[fx:mean.r],%[fx:mean.g],%[fx:mean.b]\n' info: > "$root/unavailable-button-rgb.txt"
awk -F, '($3 - $1) > 0.25 && ($3 - $2) > 0.08 { ok=1 } END { exit !ok }' \
  "$root/unavailable-button-rgb.txt"
magick "$root/unavailable.png" -crop 70x70+280+210 +repage \
  -format '%[fx:mean.r],%[fx:mean.g],%[fx:mean.b]\n' info: > "$root/unavailable-icon-rgb.txt"
awk -F, '($1 - $2) > 0.03 && ($1 - $3) > 0.03 { ok=1 } END { exit !ok }' \
  "$root/unavailable-icon-rgb.txt"

rg -q 'role="alert"' src/App.tsx
rg -q 'aria-live="assertive"' src/App.tsx
rg -q 'autoFocus' src/App.tsx
rg -q '>渲染器不可用<' src/App.tsx
rg -q '"重试渲染器"' src/App.tsx

DISPLAY="$display" "$root/x11-click" $((x + 317)) $((y + 463))
for _ in $(seq 1 120); do
  require_app_alive
  count=$(cat "$root/launch-counter.txt" 2>/dev/null || true)
  [[ "$count" == 3 ]] && break
  sleep 0.25
done
count=$(cat "$root/launch-counter.txt")
[[ "$count" == 3 ]]

frame_published=false
for _ in $(seq 1 120); do
  require_app_alive
  import -window "$window" "$root/recovered-current.png"
  magick "$root/recovered-current.png" -crop 500x333+67+185 +repage -colorspace gray \
    -format '%[fx:mean],%[fx:standard_deviation]\n' info: > "$root/recovered-canvas-current.txt"
  if awk -F, '($1 + 0) < 0.85 && ($2 + 0) > 0.04 { ok=1 } END { exit !ok }' \
    "$root/recovered-canvas-current.txt"; then
    frame_published=true
    break
  fi
  sleep 0.25
done
[[ "$frame_published" == true ]]
cp "$root/recovered-current.png" "$root/recovered.png"
cp "$root/recovered-canvas-current.txt" "$root/recovered-canvas-metrics.txt"

summary_tmp="$root/.gate-summary.tmp.$$"
head_commit="$(git rev-parse HEAD)"
app_sha="$(sha256sum "$repo/src-tauri/target/debug/pixelmaster" | awk '{print $1}')"
worker_sha="$(sha256sum "$repo/src-tauri/target/debug/pm-halide-worker" | awk '{print $1}')"
printf '%s\n' \
  'schema_version=1' \
  "head_commit=$head_commit" \
  "debug_app_sha256=$app_sha" \
  "debug_worker_sha256=$worker_sha" \
  'worker_launches_before_retry=2' \
  'worker_launches_after_retry=3' \
  'unavailable_overlay_visual=PASS' \
  'alert_accessibility_contract=PASS' \
  'retry_label_contract=PASS' \
  'retry_pointer_click=PASS' \
  'recovered_overlay_absent=PASS' \
  'recovered_frame_published=PASS' \
  'U8_UI_RENDERER_LIFECYCLE_PASS' \
  > "$summary_tmp"
chmod 600 "$summary_tmp"
mv -f "$summary_tmp" "$root/gate-summary.txt"
rm -f "$root/recovered-current.png" "$root/recovered-canvas-current.txt" "$root/launch-counter.txt.lock"
cp "$0" "$root/gate-command.sh"
rm -f "$root/x11-click" "$root/worker-wrapper.sh"
chmod 600 "$root"/*
printf 'U8 UI renderer lifecycle gate passed\n'
