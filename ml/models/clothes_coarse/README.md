# `clothes_coarse` — 服装去大褶皱 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `clothes_coarse` |
| 中文功能 | 服装去大褶皱 |
| 所属类别 | 服装精修 |
| 推荐架构 | 4 通道 `[RGB+Mask]` 隔离残差 U-Net (`MaskedBodyUNet` / `RetouchUNetV2`) |
| 输入张量 | `[1, 4, 512, 512]` `float32`（[R, G, B, mask]，范围 `[0, 1]`） |
| 输出张量 | `[1, 3, 512, 512]` `float32`（RGB `[0, 1]`，满强度 `degree=100` 端点） |
| 掩码类型 | `cloth_seg` |
| 导出路径 | `ml/exports/retouch/clothes_coarse.onnx` + `clothes_coarse.onnx.export.json` |

---

## 1. 训练集下载、存放位置与命名规范

| 数据集 | 官方下载地址 | 推荐存放路径 | 命名规范 |
|---|---|---|---|
| **ATR Human Parsing** | https://github.com/lemondan/HumanParsing-Dataset | `ml/data/shared/atr/extracted/humanparsing/` | `JPEGImages/<id>.jpg` |
| **CIHP Multi-Human Parsing** | https://github.com/Engineering-Course/CIHP_PGN | `ml/data/shared/cihp/extracted/instance-level_human_parsing/` | `Training/Images/<id>.jpg` |
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |

> 若目标症状在公开通用人像集中出现频率较低，可在 `ml/data/shared/custom_clothes_coarse/` 下补充对应高清正样本（任意 `.png` / `.jpg` 命名即可）。

下载与本地目录核验：

```bash
python3 ml/scripts/download_datasets.py --dataset atr
python3 ml/scripts/download_datasets.py --verify
```

---

## 2. 训练集预处理（裁剪方式、背景策略与掩码生成）

- **背景与掩码策略**：不需要去背景；使用 `--preset clothes_roi` 与 `body_parsing_convnext29` 的 **`cloth_seg`**（类别 1, 9, 10, 13, 18, 19, 23）掩码，确保皮肤、首饰与背景零侵蚀。
- **ROI 预设与采样要点**：预处理预设 `--preset clothes_roi`，输出分辨率 `512×512`，掩码类型 `--mask-kind cloth_seg`。重点覆盖衬衫、西装、礼服、T 恤等大块折痕明显的面料，同时保留纽扣、印花图案与衣领结构。
- **前置开源模型准备**：预处理脚本依赖开源检测/解析模型，首次运行前执行：
  ```bash
  python3 scripts/download-models.py --required-only
  ```
- **预处理脚本**：[`ml/scripts/preprocess_retouch_dataset.py`](../../scripts/preprocess_retouch_dataset.py)

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/scripts/preprocess_retouch_dataset.py \
  --src-dir ml/data/shared/atr/extracted/humanparsing \
  --out-dir ml/data/models/clothes_coarse/pairs/v2-dataset \
  --preset clothes_roi \
  --mask-kind cloth_seg \
  --size 512 \
  --bg-mode keep
```

脚本会在 `ml/data/models/clothes_coarse/pairs/v2-dataset/` 下生成统一零填充命名的 `inputs/000001.png` 与对应的 `masks/000001.png`。如需将掩码外像素强制置黑/置白，可将 `--bg-mode` 改为 `black` 或 `white`（默认 `keep` 效果最佳）。

---

## 3. 教师模型 / 目标图落地规范

> 本任务不提供或说明任何闭源教师模型。你可以使用专业人工精修成对图、合规自研教师管线或合成退化对生成满强度（`degree = 100`）目标图，只需严格遵循以下目录与命名契约即可直接接入训练。

### 3.1 目标图输出位置与命名

将每一张输入图 `inputs/<id>.png` 对应的满强度精修结果保存到同级 `targets/` 目录，要求 **文件名 `<id>.png` 完全一致、分辨率严格为 `512×512`、无损 RGB PNG（sRGB 8-bit）**：

```text
ml/data/models/clothes_coarse/pairs/v2-dataset/
├── inputs/         # 000001.png, 000002.png, ... (预处理输出的 512×512 原图)
├── targets/        # 000001.png, 000002.png, ... (满强度精修目标图, 与 inputs 同名同尺寸)
├── masks/          # 8-bit 灰度掩码 PNG (512×512, 0=保护区, 255=允许修改, 语义=cloth_seg)
└── manifest.json   # 由 build_pair_manifest.py 自动生成
```

- **掩码外严格保持原图**：对于 4 通道模型，目标图在 `masks/<id>.png == 0` 的像素应等于原图；
- **正负样本配比**：建议保留约 `10%–20%` 无需修改的干净人像负样本（`target == input`），显著抑制模型误修与全局漂移。

### 3.2 生成与校验 `manifest.json`

目标图准备完成后，运行 [`ml/scripts/build_pair_manifest.py`](../../scripts/build_pair_manifest.py) 自动校验尺寸匹配、统计正负样本并生成训练/验证集划分：

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/clothes_coarse/pairs/v2-dataset \
  --feature clothes_coarse \
  --mask-kind cloth_seg \
  --val-ratio 0.08 \
  --check-pixels
```

---

## 4. 开始训练、导出 ONNX 与生成对比图

### 4.1 启动训练与自动发布 ONNX

统一训练脚本：[`ml/train/train_retouch_v2.py`](../../train/train_retouch_v2.py)（支持单/多数据源加权混合、SE 注意力、4/5 级下采样、EMA、严格掩码零泄露验证与自动 ONNX 导出）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_retouch_v2.py \
  --feature clothes_coarse \
  --sources ml/data/models/clothes_coarse/pairs/v2-dataset:1.0 \
  --in-ch 4 --base 32 --stages 4 --native-size 512 --crop 384 --mask-kind cloth_seg --epochs 28 --steps-per-epoch 220 --batch 16 --lr 3e-4 --act-thr-u8 2.5 \
  --publish
```

> 若同时混入多个数据目录（例如真实公开人像 + 专项补充样本），可用 `--sources dirA:0.7 dirB:0.3` 设定采样权重。加上 `--publish` 后会自动导出至 `ml/exports/retouch/clothes_coarse.onnx` 并写入 `clothes_coarse.onnx.export.json` 校验报告。

### 4.2 生成对比图与指标验收

评估与可视化对比脚本：[`ml/scripts/eval_compare_grid.py`](../../scripts/eval_compare_grid.py)

生成 5 列并排对比图（**`原图 | Teacher 目标图 | Student 预测图 | Teacher Delta ×6 | Student Delta ×6`**），并自动打印每张图与整体平均的 `Cosine 相似度`、`幅度比 r`、`活跃区 MAE (u8)` 与 `零掩码泄露 max|d|`：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/scripts/eval_compare_grid.py \
  --task retouch \
  --onnx ml/exports/retouch/clothes_coarse.onnx \
  --pair-dir ml/data/models/clothes_coarse/pairs/v2-dataset \
  --out ml/evaluations/clothes_coarse_compare.jpg \
  --num 6 \
  --delta-gain 6
```

### 4.3 推荐验收标准

| 指标 | 建议达标线 |
|---|---|
| 方向余弦相似度 `Cosine` | `>= 0.88`（优秀 `>= 0.92`） |
| 强度幅度比 `r` (`‖Δ_student‖ / ‖Δ_teacher‖`) | `0.85 ~ 1.15` |
| 掩码外泄露 `Zero-Mask Leak` | `== 0.000000`（数学级硬隔离） |
| 目视 Delta 对比图 | 仅在目标症状解剖位置有清晰响应，无额头/眼周/眉发/背景误触 |
