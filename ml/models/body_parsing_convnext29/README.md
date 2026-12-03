# `body_parsing_convnext29` — 29 类全局注意力人体语义解析模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `body_parsing_convnext29` (v2) |
| 所属类别 | 语义解析（核心全身皮肤/衣物/头发/前景抠图模型） |
| 网络架构 | ConvNeXt-Small + Global Self-Attention (1/32 ViT + 1/16 SRA) + 160ch FPN + 高清 RGB 边缘 Stem |
| 输入张量 | `input`: `[1, 3, 1024, 768]` `float32`（ImageNet 归一化 RGB，高 1024 × 宽 768） |
| 输出张量 | `output`: `[1, 29, 256, 192]` `float32`（29 类 Goliath 语义 logits） |
| 导出路径 | `models/custom/body_parsing_convnext29.onnx` |

### 核心语义分组（与 `rust/pm-ai/src/body_parser.rs` 严格一致）

- `0`: 背景 (`background`)
- `3`: 面部与颈部 (`face_neck`)
- `4`: 头发 (`hair`)
- `1, 9, 10, 13, 18, 19, 23`: 服装与配饰 (`Clothes`)
- `5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 20, 21, 22`: 躯干/手臂/腿部/手脚皮肤 (`BodySkin`)
- `24..28`: 唇部、牙齿与口腔 (`MouthTeeth`)

---

## 1. 训练集下载、存放位置与命名规范

本模型融合 6 个公开人像与人体解析域，覆盖全身、半身、多人与手臂封闭背景空洞（比心/叉腰/V 字手势）：

| 数据集 | 官方下载地址 | 推荐存放路径 | 命名规范 |
|---|---|---|---|
| **PPR10K** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source.zip` 或 `source/` | `<group>_<idx>.tif` / `<id>.jpg` |
| **EasyPortrait** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/images/train/` | `<uuid>.jpg` |
| **ATR** | https://github.com/lemondan/HumanParsing-Dataset | `ml/data/shared/atr/extracted/humanparsing/JPEGImages/` | `<id>.jpg` |
| **CIHP** | https://github.com/Engineering-Course/CIHP_PGN | `ml/data/shared/cihp/extracted/instance-level_human_parsing/Training/Images/` | `<id>.jpg` |
| **CRHD-3K** | 公开高清人像集或自备高清棚拍原图 | `ml/data/shared/crhd3k/target_verified/CRHD-3K_gt/` | `<id>.png` / `<id>.jpg` |
| **FFHQ** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |

检查下载完整性：

```bash
python3 ml/scripts/download_datasets.py --verify
```

---

## 2. 训练集预处理与 3. 开源教师蒸馏说明

- **是否需要去背景**：**不需要在预处理阶段删背景**；相反，脚本会生成开源 **BiRefNet-Portrait** 连续前景 Alpha 蒙版（`alpha/<id>.png`），在训练阶段以 50% 概率做 **随机背景 Alpha Copy-Paste 合成增强**，强迫模型区分手臂围成的封闭背景空洞（防止误判为衣服）。
- **是否需要截取头部/人体**：自动做 `3:4`（`768×1024`）全图缩放 + 部分紧身人像 `3:4` 裁切，兼顾全身照与近景人像。
- **完全开源的双教师体系**：
  1. **Meta Sapiens2-1B-Seg**（开源 29 类 Goliath 人体分割大模型）：https://huggingface.co/facebook/sapiens2-seg-1b ，放置于 `models/pretrained/sapiens/sapiens2_1b_seg.onnx`（需同目录 companion `.onnx.data`）。
  2. **BiRefNet-Portrait**（开源高精度发丝/空洞人像抠图）：https://huggingface.co/ZhengPeng7/BiRefNet-portrait ，可通过 `python3 scripts/download-models.py --group matting` 自动下载至 `models/pretrained/matting/birefnet_portrait.onnx`。

运行开源蒸馏与预处理脚本 [`ml/scripts/distill_body_parsing_sapiens.py`](../../scripts/distill_body_parsing_sapiens.py)：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/scripts/distill_body_parsing_sapiens.py \
  --chunked --resume
```

输出目录与命名规范：

```text
ml/data/models/body_seg_29/v2-sapiens1b-hires/
├── images/         # <domain>_<id>.jpg  (768x1024 高清原图)
├── labels/         # <domain>_<id>.png  (192x256 8-bit 29 类硬标签)
├── alpha/          # <domain>_<id>.png  (384x512 BiRefNet 连续前景 Alpha)
├── soft/           # <domain>_<id>.npz  (192x256 Top-3 软 logits 蒸馏目标)
└── manifest.json   # train / val 划分索引
```

---

## 4. 开始训练、导出 ONNX 与生成对比图

### 4.1 启动训练与导出

训练脚本：[`ml/train/train_body_parsing.py`](../../train/train_body_parsing.py)（含封闭空洞 6× 难例加权 CE + Top-3 软蒸馏 KL + 前景 BCE/Dice + EMA + 自动 ONNX 导出与校验）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_body_parsing.py \
  --epochs 36 --batch 8 --lr 2e-4
```

训练完成后会自动导出单文件 FP32 ONNX 至 `models/custom/body_parsing_convnext29.onnx`。

### 4.2 生成对比图与量化验收

对比评估脚本：[`ml/scripts/eval_compare_grid.py`](../../scripts/eval_compare_grid.py)（展示 `原图 | Sapiens 教师叠加 | Student 预测叠加 | 红色误差高亮`，并输出 `fg_iou`）：

```bash
python3 ml/scripts/eval_compare_grid.py \
  --task body_parsing \
  --onnx models/custom/body_parsing_convnext29.onnx \
  --pair-dir ml/data/models/body_seg_29/v2-sapiens1b-hires \
  --out ml/evaluations/body_parsing_compare.jpg \
  --num 6
```
