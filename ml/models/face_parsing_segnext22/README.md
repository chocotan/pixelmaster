# `face_parsing_segnext22` — 22 类高精度面部语义解析模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `face_parsing_segnext22` |
| 所属类别 | 语义解析（核心前置保护模型） |
| 网络架构 | SegNeXt (MSCAN 多尺度大核条状卷积注意力编码器 + FPN 解码器) |
| 输入张量 | `input`: `[1, 3, 512, 512]` `float32`（RGB `[0,1]` 经 ImageNet 均值 `[0.485,0.456,0.406]` / 方差 `[0.229,0.224,0.225]` 归一化） |
| 输出张量 | `output`: `[1, 22, 512, 512]` `float32`（22 类像素级 logits） |
| 导出路径 | `models/custom/face_parsing_segnext22.onnx` |

### 22 类语义索引契约（与 `rust/pm-ai/src/parser.rs` 严格一致）

`0: background`, `1: skin`, `2: nose`, `3: eye_g (眼镜)`, `4: left_eye_white (左眼白)`, `5: right_eye_white (右眼白)`, `6: l_brow`, `7: r_brow`, `8: l_ear`, `9: r_ear`, `10: mouth (口腔)`, `11: u_lip`, `12: l_lip`, `13: hair`, `14: hat`, `15: ear_r`, `16: neck_l`, `17: neck`, `18: cloth`, `19: left_iris (左虹膜)`, `20: right_iris (右虹膜)`, `21: teeth (牙齿)`。

---

## 1. 训练集下载、存放位置与命名规范

| 数据集 | 官方下载地址 | 推荐存放路径 | 文件命名规范 |
|---|---|---|---|
| **CelebAMask-HQ (核心)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | 原图 `CelebA-HQ-img/{0..29999}.jpg`；分部件掩码 `CelebAMask-HQ-mask-anno/{0..14}/{00000..29999}_<part>.png` |
| **LaPa (大姿态增强，可选)** | https://github.com/JDAI-CV/lapa-dataset | `ml/data/shared/lapa/LaPa/` | `{train,val,test}/images/<id>.jpg` 与 `labels/<id>.png` |

可通过统一工具核验下载状态：

```bash
python3 ml/scripts/download_datasets.py --dataset celebamask-hq
python3 ml/scripts/download_datasets.py --verify
```

---

## 2. 训练集预处理（裁剪、背景策略与 22 类标签合并）

- **是否需要去背景**：**不需要**。必须保留原始自然背景，让模型学会准确分离 `0: background` 与 `13: hair` / `18: cloth`。
- **是否需要截取头部**：CelebAMask-HQ 原图本身已是标准对齐头部方图，统一缩放至 `512×512` 即可；若引入其他半身照片，可先按人脸检测框 1.35× 扩展裁成方形再缩放至 `512×512`。
- **预处理脚本**：[`ml/scripts/prepare_face_parsing_22.py`](../../scripts/prepare_face_parsing_22.py)

```bash
python3 ml/scripts/prepare_face_parsing_22.py \
  --celeba-dir ml/data/shared/celebamask-hq/CelebAMask-HQ \
  --out-dir ml/data/models/face_parsing/prepared \
  --size 512
```

输出目录结构与命名：

```text
ml/data/models/face_parsing/prepared/
├── images/         # 00000.png ~ 29999.png (512x512 RGB)
├── labels/         # 00000.png ~ 29999.png (512x512 8-bit 灰度图, 像素值 0..21)
└── manifest.json   # train_ids / val_ids 划分
```

---

## 3. 教师模型 / 标注真值生成说明（完全开源）

本模型采用**全开源监督标注体系**，无需闭源教师：

1. **基础 19 类真值**：直接来自公开数据集 **CelebAMask-HQ** 官方手工标注（`skin`, `nose`, `l_brow`, `r_brow`, `l_eye`, `r_eye`, `u_lip`, `l_lip`, `mouth`, `hair`, `neck`, `cloth` 等）。
2. **扩展 3 类（巩膜 / 虹膜 / 牙齿）**：`prepare_face_parsing_22.py` 自动将 `l_eye/r_eye` 拆分为 `left_eye_white (4)` / `right_eye_white (5)` 与 `left_iris (19)` / `right_iris (20)`，将 `mouth (10)` 拆分为口腔与 `teeth (21)`；如需更高精度的眼白与牙齿边缘，可配合开源 **Segment Anything (SAM / SAM-2)** 对眼部与口腔区域做二次精细分割并覆盖写入 `labels/<id>.png`。
3. **可选开源框架复现**：除本仓内置的独立 PyTorch 脚本外，也可使用官方开源 [Visual-Attention-Network/SegNeXt](https://github.com/Visual-Attention-Network/SegNeXt) 加载同一份 `prepared/` 数据训练并导出 `opset=17` ONNX。

---

## 4. 开始训练、导出 ONNX 与生成对比图

### 4.1 启动训练与导出

训练脚本：[`ml/train/train_face_parsing.py`](../../train/train_face_parsing.py)

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_face_parsing.py \
  --data-dir ml/data/models/face_parsing/prepared \
  --run-dir ml/runs/face_parsing_segnext22 \
  --epochs 40 --batch 16 --lr 3e-4 \
  --export-onnx models/custom/face_parsing_segnext22.onnx
```

### 4.2 生成对比图与量化验收

对比评估脚本：[`ml/scripts/eval_compare_grid.py`](../../scripts/eval_compare_grid.py)（输出 4 列：`原图 | GT 标注叠加 | Student 预测叠加 | 红色误差高亮`，并打印 `fg_iou` 与像素差异占比）：

```bash
python3 ml/scripts/eval_compare_grid.py \
  --task face_parsing \
  --onnx models/custom/face_parsing_segnext22.onnx \
  --pair-dir ml/data/models/face_parsing/prepared \
  --out ml/evaluations/face_parsing_compare.jpg \
  --num 6
```
