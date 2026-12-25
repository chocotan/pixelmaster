# `face_wrinkles` — Unified Facial Wrinkle Removal

Unified single-pass `1024×1024` facial wrinkle removal model replacing the 8 legacy per-zone models (`ttw`, `czw`, `yzw`, `bbw`, `flw`, `ljw`, `mow`, `zzw`).

## Covered Zones

| Zone ID | Description |
|---|---|
| `forehead_wrinkles` | Horizontal forehead lines |
| `frown_wrinkles` | Glabellar frown lines |
| `crow_feet` | Outer-eye crow's feet |
| `nasal_wrinkles` | Nasal bridge bunny lines |
| `nasolabial_folds` | Nasolabial folds (independent left/right strength) |
| `cheek_wrinkles` | Malar / cheek creases |
| `marionette_lines` | Oral-commissure marionette lines |
| `perioral_wrinkles` | Radial perioral lines |

## Contract & Architecture

- **Input**: Canonical landmark-aligned `1024×1024` face crop (`models/retouch/face_wrinkles.onnx` + `face_wrinkles.template.bin`).
- **Output**: Residual facial wrinkle removal delta with per-zone runtime masking and independent left/right nasolabial weighting.
- **Training Data**: Feature-first queries from `ml/data/catalog.sqlite` (`feature='face_wrinkles'` + per-zone tags), mixing public HD real portraits (`ppr10k`, `ffhq`, `celebamask-hq`, `lapa`, `easyportrait`) with 2K synthetic `face_wrinkles` positives and smooth-skin hard negatives (`min_short_edge >= 1024`, zero eval-suite leakage via `blocked_shas`).
- **Evaluation**: Full `ml/data/eval_suites/comfy_accept_v1/face_50/` and real-camera reference sweep (`ml/eval/wrinkles/`), checking per-zone direction cosine, signed amplitude ratio, quiet-skin leak, cheek luminance bias, and pore texture preservation.
