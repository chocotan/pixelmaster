# `body_hlsmooth` — 身体高低频磨皮 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `body_hlsmooth` |
| 中文功能 | 身体高低频磨皮 |
| 所属类别 | 身体与手部 |
| 推荐架构 | 4 通道 `RetouchUNetV2` (`512×512`, **开源保边双边高低频分离教师**) |
| 输入张量 | `[1, 4, 512, 512]` `float32`（[R, G, B, mask]，范围 `[0, 1]`） |
| 输出张量 | `[1, 3, 512, 512]` `float32`（RGB `[0, 1]`，满强度 `degree=100` 端点） |
| 掩码类型 | `body_only_seg` |
| 导出路径 | `ml/exports/retouch/body_hlsmooth.onnx` + `body_hlsmooth.onnx.export.json` |

---

## 1. 训练集下载、存放位置与命名规范

| 数据集 | 官方下载地址 | 推荐存放路径 | 命名规范 |
|---|---|---|---|
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |
| **CRHD-3K / 高清人像集** | 公开高分辨率人像集或自备棚拍原图 | `ml/data/shared/crhd3k/images/` | `<id>.png` / `<id>.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |

> 若目标症状在公开通用人像集中出现频率较低，可在 `ml/data/shared/custom_body_hlsmooth/` 下补充对应高清正样本（任意 `.png` / `.jpg` 命名即可）。

下载与本地目录核验：

```bash
python3 ml/scripts/download_datasets.py --dataset ppr10k
python3 ml/scripts/download_datasets.py --verify
```

---

## 2. 训练集预处理（裁剪方式、背景策略与掩码生成）

- **背景与掩码策略**：不需要去背景；掩码必须使用 **`body_only_seg`**（`body_parsing_convnext29` 躯干/四肢皮肤类并严格剔除膨胀后的面部区域），与 Rust 生产语义 `semantic=4` 完全一致。
- **ROI 预设与采样要点**：预处理预设 `--preset body_skin`，输出分辨率 `512×512`，掩码类型 `--mask-kind body_only_seg`。本模型无需任何闭源教师！直接使用开源脚本 `ml/scripts/gen_body_hlsmooth_teacher.py` 生成保边双边低频均匀化 + `0.55×` 高频毛孔保留目标图，端到端完全开源可复现。
- **前置开源模型准备**：预处理脚本依赖开源检测/解析模型，首次运行前执行：
  ```bash
  python3 scripts/download-models.py --required-only
  ```
- **预处理脚本**：[`ml/scripts/preprocess_retouch_dataset.py`](../../scripts/preprocess_retouch_dataset.py)

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/scripts/preprocess_retouch_dataset.py \
  --src-dir ml/data/shared/ppr10k/source \
  --out-dir ml/data/models/body_hlsmooth/pairs/v2-dataset \
  --preset body_skin \
  --mask-kind body_only_seg \
  --size 512 \
  --bg-mode keep
```

脚本会在 `ml/data/models/body_hlsmooth/pairs/v2-dataset/` 下生成统一零填充命名的 `inputs/000001.png` 与对应的 `masks/000001.png`。如需将掩码外像素强制置黑/置白，可将 `--bg-mode` 改为 `black` 或 `white`（默认 `keep` 效果最佳）。

---

## 3. 教师模型 / 目标图生成说明（完全开源算法教师）

本模型采用**全开源的保边双边滤波高低频分离算法教师（Frequency Separation）**，无需任何闭源权重：

1. 对皮肤掩码外缘做窄带 Telea 肤色外推，消除衣领与深色背景在双边滤波时的黑边渗透；
2. 采用两级保边双边滤波平滑低频斑驳色块与光影不均，同时保持肢体与锁骨轮廓锐利；
3. 按 `--hf-keep 0.55` 比例保留高频皮肤毛孔纹理，并严格在 `masks/<id>.png` 内合成，掩码外与原图逐像素一致。

运行开源目标生成脚本 [`ml/scripts/gen_body_hlsmooth_teacher.py`](../../scripts/gen_body_hlsmooth_teacher.py)：

```bash
python3 ml/scripts/gen_body_hlsmooth_teacher.py \
  --pair-dir ml/data/models/body_hlsmooth/pairs/v2-dataset \
  --hf-keep 0.55
```

生成后构建并校验 `manifest.json`：

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/body_hlsmooth/pairs/v2-dataset \
  --feature body_hlsmooth \
  --mask-kind body_only_seg \
  --check-pixels
```

---

## 4. 开始训练、导出 ONNX 与生成对比图

### 4.1 启动训练与自动发布 ONNX

统一训练脚本：[`ml/train/train_retouch_v2.py`](../../train/train_retouch_v2.py)（支持单/多数据源加权混合、SE 注意力、4/5 级下采样、EMA、严格掩码零泄露验证与自动 ONNX 导出）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_retouch_v2.py \
  --feature body_hlsmooth \
  --sources ml/data/models/body_hlsmooth/pairs/v2-dataset:1.0 \
  --in-ch 4 --base 32 --stages 4 --native-size 512 --crop 384 --mask-kind body_only_seg --epochs 30 --steps-per-epoch 220 --batch 16 --lr 3e-4 --act-thr-u8 2.0 \
  --publish
```

> 若同时混入多个数据目录（例如真实公开人像 + 专项补充样本），可用 `--sources dirA:0.7 dirB:0.3` 设定采样权重。加上 `--publish` 后会自动导出至 `ml/exports/retouch/body_hlsmooth.onnx` 并写入 `body_hlsmooth.onnx.export.json` 校验报告。

### 4.2 生成对比图与指标验收

评估与可视化对比脚本：[`ml/scripts/eval_compare_grid.py`](../../scripts/eval_compare_grid.py)

生成 5 列并排对比图（**`原图 | Teacher 目标图 | Student 预测图 | Teacher Delta ×6 | Student Delta ×6`**），并自动打印每张图与整体平均的 `Cosine 相似度`、`幅度比 r`、`活跃区 MAE (u8)` 与 `零掩码泄露 max|d|`：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/scripts/eval_compare_grid.py \
  --task retouch \
  --onnx ml/exports/retouch/body_hlsmooth.onnx \
  --pair-dir ml/data/models/body_hlsmooth/pairs/v2-dataset \
  --out ml/evaluations/body_hlsmooth_compare.jpg \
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
