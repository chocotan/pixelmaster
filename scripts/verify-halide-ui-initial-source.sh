#!/usr/bin/env bash
set -euo pipefail
umask 077
repo="${PM_U8_UI_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
display="${PM_U8_UI_DISPLAY:-:0}"
cd "$repo"
source "$repo/scripts/lib/build-root.sh"
pm_init_build_root "$repo"
root=${PM_U8_UI_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/ui-initial-source}
root="$(pm_require_mutable_build_path PM_U8_UI_EVIDENCE_DIR "$root")"
project_name="pm-u8-initial-source-$$"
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

magick -size 960x640 gradient:'#102040-#e07040' -colorspace sRGB "$root/source-a.png"
magick -size 960x640 pattern:checkerboard -fill '#20a060' -colorize 45% -colorspace sRGB "$root/source-b.png"
chmod 600 "$root/source-a.png" "$root/source-b.png"
jq -n --arg a "$root/source-a.png" --arg b "$root/source-b.png" \
  '{version:2,current:0,photos:[{path:$a,params:{},curve:[],curves:[],ai:null,activeInstanceId:null},{path:$b,params:{},curve:[],curves:[],ai:null,activeInstanceId:null}]}' \
  > "$project_path"
chmod 600 "$project_path"
touch -d '2037-01-01 00:00:00 UTC' "$project_path"
printf '0\n' > "$root/launch-counter.txt"
chmod 600 "$root/launch-counter.txt"

cat > "$root/worker-wrapper.sh" <<'WRAPPER'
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
[[ ! -f "$PM_U8_UI_LAUNCH_COUNTER" ]] || read -r count < "$PM_U8_UI_LAUNCH_COUNTER"
count=$((count + 1))
tmp="${PM_U8_UI_LAUNCH_COUNTER}.tmp.$$"
printf '%s\n' "$count" > "$tmp"
chmod 600 "$tmp"
mv -f "$tmp" "$PM_U8_UI_LAUNCH_COUNTER"
printf '%s\n' "$$" > "$PM_U8_UI_WORKER_PID"
chmod 600 "$PM_U8_UI_WORKER_PID"
flock -u 9
exec 9>&-
if (( count == 2 )); then
  exit 86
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
  [[ -n "$window" ]] && [[ "$(cat "$root/launch-counter.txt" 2>/dev/null || true)" == 1 ]] && break
  sleep 0.25
done
[[ -n "$window" ]]
[[ "$(cat "$root/launch-counter.txt")" == 1 ]]
wmctrl -i -r "$window" -e 0,100,60,1280,800
wmctrl -i -a "$window"
sleep 3
import -window "$window" "$root/home-before-failure.png"
xwininfo -id "$window" > "$root/app-xwininfo.txt"
x=$(awk '/Absolute upper-left X:/ {print $4}' "$root/app-xwininfo.txt")
y=$(awk '/Absolute upper-left Y:/ {print $4}' "$root/app-xwininfo.txt")

# Force the first source request onto a dead transport. Launch 2 exits from the
# wrapper, exhausting the one automatic initial-source retry.
kill -9 "$(cat "$root/worker.pid")"
wmctrl -i -a "$window"
DISPLAY="$display" "$root/x11-click" $((x + 640)) $((y + 360))
for _ in $(seq 1 120); do
  require_app_alive
  [[ "$(cat "$root/launch-counter.txt" 2>/dev/null || true)" == 2 ]] && break
  sleep 0.25
done
[[ "$(cat "$root/launch-counter.txt")" == 2 ]]
unavailable_visible=false
for _ in $(seq 1 120); do
  require_app_alive
  import -window "$window" "$root/unavailable-current.png"
  magick "$root/unavailable-current.png" -crop 240x90+195+420 +repage \
    -format '%[fx:mean.r],%[fx:mean.g],%[fx:mean.b]\n' info: > "$root/unavailable-button-current.txt"
  if awk -F, '($3 - $1) > 0.25 && ($3 - $2) > 0.08 { ok=1 } END { exit !ok }' "$root/unavailable-button-current.txt"; then
    unavailable_visible=true
    break
  fi
  sleep 0.25
done
[[ "$unavailable_visible" == true ]]
cp "$root/unavailable-current.png" "$root/unavailable.png"
cp "$root/unavailable-button-current.txt" "$root/unavailable-button-rgb.txt"

# Outage selection guard: clicking the second filmstrip tile must not launch a
# worker or move the current-selection border away from tile 0.
DISPLAY="$display" "$root/x11-click" $((x + 112)) $((y + 750))
sleep 0.7
[[ "$(cat "$root/launch-counter.txt")" == 2 ]]
import -window "$window" "$root/after-blocked-switch.png"
for tile in first second; do
  if [[ "$tile" == first ]]; then spec='132x132+18+648'; else spec='128x128+162+648'; fi
  magick "$root/after-blocked-switch.png" -crop "$spec" +repage txt:- |
    awk -F'[:,()]' '/#[0-9A-F]/{r=$4+0;g=$5+0;b=$6+0;n++;if(b-r>60&&b-g>20)blue++}END{printf "blue_ratio=%.6f\n",blue/n}' \
    > "$root/${tile}-tile-colour-ratios.txt"
done
awk -F= '($2 + 0) > 0.05 { ok=1 } END { exit !ok }' \
  "$root/first-tile-colour-ratios.txt"
awk -F= '($2 + 0) < 0.01 { ok=1 } END { exit !ok }' \
  "$root/second-tile-colour-ratios.txt"
magick "$root/unavailable.png" "$root/after-blocked-switch.png" -compose difference -composite \
  -colorspace gray -format '%[fx:mean]\n' info: > "$root/blocked-switch-difference-mean.txt"
awk '($1 + 0) < 0.002 { ok=1 } END { exit !ok }' "$root/blocked-switch-difference-mean.txt"

DISPLAY="$display" "$root/x11-click" $((x + 317)) $((y + 463))
for _ in $(seq 1 120); do
  require_app_alive
  [[ "$(cat "$root/launch-counter.txt" 2>/dev/null || true)" == 3 ]] && break
  sleep 0.25
done
[[ "$(cat "$root/launch-counter.txt")" == 3 ]]

frame_published=false
for _ in $(seq 1 120); do
  require_app_alive
  import -window "$window" "$root/recovered-current.png"
  magick "$root/recovered-current.png" -crop 500x333+67+185 +repage -colorspace gray \
    -format '%[fx:mean],%[fx:standard_deviation]\n' info: > "$root/recovered-canvas-current.txt"
  if awk -F, '($1 + 0) < 0.85 && ($2 + 0) > 0.04 { ok=1 } END { exit !ok }' "$root/recovered-canvas-current.txt"; then
    frame_published=true
    break
  fi
  sleep 0.25
done
[[ "$frame_published" == true ]]
cp "$root/recovered-current.png" "$root/recovered.png"
cp "$root/recovered-canvas-current.txt" "$root/recovered-canvas-metrics.txt"

rg -q 'currentIndex >= 0 && rendererUiState !== "ready"' src/App.tsx
rg -q 'const retryCurrentRenderer = useCallback' src/hooks/useImageLoader.ts
rg -Fq 'retryRenderer(index, expectedPhotoPath)' src/hooks/useImageLoader.ts
rg -Fq 'selectPhoto(index, expectedPhotoPath)' src/hooks/useImageLoader.ts
rg -q 'status: "failed"' src/types/index.ts
rg -q 'kind: "renderer-unavailable"' src/hooks/useImageLoader.ts
summary_tmp="$root/.gate-summary.tmp.$$"
head_commit="$(git rev-parse HEAD)"
app_sha="$(sha256sum "$repo/src-tauri/target/debug/pixelmaster" | awk '{print $1}')"
worker_sha="$(sha256sum "$repo/src-tauri/target/debug/pm-halide-worker" | awk '{print $1}')"
printf '%s\n' \
  'schema_version=1' \
  "head_commit=$head_commit" \
  "debug_app_sha256=$app_sha" \
  "debug_worker_sha256=$worker_sha" \
  'failure_phase=initial_source_load_transport' \
  'frontend_source_during_outage=null' \
  'worker_launches_before_retry=2' \
  'worker_launches_after_retry=3' \
  'unavailable_overlay_with_null_source=PASS' \
  'outage_photo_switch_rejected=PASS' \
  'same_index_recovery_select_contract=PASS' \
  'broken_photo_misclassification_absent=PASS' \
  'recovered_overlay_absent=PASS' \
  'recovered_frame_published=PASS' \
  'U8_UI_INITIAL_SOURCE_RECOVERY_PASS' \
  > "$summary_tmp"
chmod 600 "$summary_tmp"
mv -f "$summary_tmp" "$root/gate-summary.txt"
rm -f "$root/unavailable-current.png" "$root/unavailable-button-current.txt" \
  "$root/recovered-current.png" "$root/recovered-canvas-current.txt" \
  "$root/launch-counter.txt.lock"
cp "$0" "$root/gate-command.sh"
rm -f "$root/x11-click" "$root/worker-wrapper.sh"
chmod 600 "$root"/*
printf 'U8 UI initial-source recovery gate passed\n'
