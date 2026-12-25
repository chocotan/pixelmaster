# `makeup_seg` — Facial Makeup Protection Segmentation Model

## 1. Purpose & Task Physics

`makeup_seg` predicts a pixel-accurate continuous soft probability mask `p ∈ [0, 1]` for decorative facial cosmetics (cheek blush, eyeshadow, eyeliner, glitter/shimmer, face-paint, forehead huadian & stage adornments) on a canonical `512×512` landmark-aligned portrait crop.

When `makeup_protect` is enabled, downstream skin smoothing and blemish/wrinkle retouching stages use this mask in a **single linear restore blend** (`out = (1 - m) * post + m * pre`), preserving genuine cosmetics while keeping bare skin, natural lips, natural eyebrows, and clean upper eyelids completely untouched (`m == 0.0`).

Key task invariants:
- **Zero bare-face false positives**: Clean bare faces (cool-fair, warm, dark, bearded, glasses) must yield `m == 0.0` so blemish/wrinkle/smoothing edits are never suppressed on unmade-up skin.
- **Zero lip & natural-brow leakage**: Lips and natural eyebrows must remain near `0.0` so intentional lip-wrinkle (`Cw`) and upper-eyelid double-eyelid-tape (`Sypt`) retouching on bare eyelids/lips is never accidentally erased.
- **Continuous probability supervision**: Trained with positive-weighted BCE + SmoothL1 + positive-only Soft-IoU + spatial gradient matching + bare-face hard-negative suppression (no binary Dice cliff, no synthetic fake-negative corruption).

## 2. Inference Input / Output Contract

| Field | Specification |
|---|---|
| **Geometry Alignment** | 142-point similarity affine warp (closed-form 2D Umeyama with scale, bilinear interpolation, zero-pad border) from detected 142-point facial landmarks (`pm_landmark_142.onnx`) to `ml/config/makeup_seg/tpl142_512.json` (`512×512`). |
| **Input Tensor** | `input`: `float32 [N, 3, 512, 512]` NCHW, **RGB** channel order, ImageNet normalized: `x = (rgb_u8 - [123.675, 116.28, 103.53]) * [0.017124753, 0.017507002, 0.017429193]`. |
| **Output Tensor** | `prob`: `float32 [N, 1, 512, 512]` NCHW, built-in Sigmoid probability `p ∈ [0, 1]`. |
| **Post-Processing LUT** | Exact piecewise transfer without blur, dilation, or `0.95` cap: `p < 0.20 -> 0`, `p > 0.95 -> 255`, `0.20 <= p <= 0.95 -> floor(255 * p)` (normalized `m = u8 / 255.0 ∈ [0, 1]`). |
| **Inverse Projection** | Inverse of the `2×3` similarity affine matrix (`cv::invertAffineTransform` / analytical 2D inverse) back into proxy or full-image space (bilinear, zero border); multi-face aggregation takes per-pixel `max` over selected faces. |

## 3. Architecture & Efficiency Targets

`MakeupSegNetV1` (`ml/train/train_makeup_seg.py`):
- Compact 5-stage Fast ResNet-FPN-Lite + Pyramid Pooling decoder (`3.72M` parameters, FP32 ONNX `14.2 MiB`, FP16 `7.1 MiB`, INT8 `3.6 MiB`).
- Pure `Conv2d + BatchNorm2d + ReLU + Bilinear Resize` (zero `ConvTranspose2d` checkerboard, folds BN cleanly into Conv at ONNX export, opset 17).
- Target latency: `< 5 ms` on CUDA GPU, fast 2-thread CPU execution.

## 4. Training Data Preparation

Prepared locally under `ml/data/models/makeup_seg/pairs/` (not committed):
- **Public HD Portrait Pools**:
  - `ppr10k` (`>= 40%` share, shoot-level grouped so frames from the same shoot never split across train/val)
  - `ffhq` (diverse studio & candid portraits)
  - `celebamask-hq` (heavy cosmetics, blush, eyeshadow, eyeliner, stage looks)
  - `lapa` (pose & boundary diversity)
  - `easyportrait` (natural lighting & bare-face diversity)
- **Class Balance**: Stratified across heavy decorative makeup (blush, eyeshadow, eyeliner, face-paint, forehead adornments), moderate makeup, and `>= 35%` clean bare-face hard negatives whose ground-truth target is strictly `0.0`.
- **Leakage Guards**: `group_overlap == 0` and `eval_testjpg_overlap == 0` verified at shard merge time.
- **Storage Format**: Lossless 8-bit RGB PNG `input/`, lossless 16-bit continuous probability PNG `target_prob_u16/` (`round(p * 65535)`), 8-bit preview `target_prob/`, and post-LUT `target_lut/`.

## 5. Evaluation & Acceptance Gates

Permanent regression suite: `ml/eval/makeup_protect/eval_makeup_seg.py` (sweeps all 191 portraits in `example-arw/test/jpg/`).
- Heavy-makeup group mean `IoU >= 0.72`; heavy blush + face-paint (`DSC08947`) `IoU >= 0.75` and recall `>= 85%`.
- Clean bare-face false positive rate (`p >= 0.20`) `< 0.5%` on bare anchors (`DSC04674`, `DSC00393` face skin) and bare cohort.
- Natural lips and natural brows near-zero leakage (`lip_ge02_pct <= 0.5%`, `lip_mean <= 0.01`).
- Active-region amplitude ratio `r ∈ [0.85, 1.15]` and low continuous MAE.
