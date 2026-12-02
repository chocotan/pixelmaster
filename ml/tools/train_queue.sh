#!/usr/bin/env bash
# Sequentially train the queued presets on GPU 1 (RTX 3080). Waits for textured (if running) to finish first.
cd "$(dirname "$0")/.."
while ps -p "$(cat logs/train_textured.pid 2>/dev/null)" >/dev/null 2>&1; do sleep 60; done
for P in neutral_gray; do
  echo "=== $P $(date) ==="
  CUDA_VISIBLE_DEVICES=1 /home/choco/venv/bin/python train/train_unet.py --pairs data/pairs --preset $P \
     --out runs/$P --epochs 40 --batch 16 --crop 384 --val-count 300 --log-every 100 --workers 8 --save-every 2 \
     --resume runs/$P/ckpt/last.pt 2>&1 | grep -v -E "Warning|^\s*$|UserWarning|detach"
done
echo "=== queue done $(date) ==="
