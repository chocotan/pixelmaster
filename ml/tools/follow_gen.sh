#!/usr/bin/env bash
# Keep generating pairs as FFHQ downloads arrive; exits when download is finished and all pairs exist.
cd "$(dirname "$0")/.."
while true; do
  CUDA_VISIBLE_DEVICES=1 /home/choco/venv/bin/python tools/gen_pairs_gpu.py --src data/ffhq/images --out data/pairs \
     --presets textured neutral_gray --size 512 --workers 6 --skip-skinless 2>&1 | grep -v -E "Warning|^\s*$|onnxruntime|^\[W"
  dl_alive=$(ps -eo args | grep -c '[d]ownload_ffhq_aria.sh')
  [ "$dl_alive" = "0" ] && { echo "download finished; pairs complete"; break; }
  sleep 120
done
