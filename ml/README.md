# PixelMaster ML — Portrait Retouching & Body Parsing Training Guide

本目录包含 PixelMaster 本地 AI 精修网络与人体语义解析网络的 **PyTorch 训练架构、方法论与可运行训练示例脚本**（最终导出为标准 FP32 ONNX，供 `pm-ai` / ONNX Runtime 本地推理）。

---

## 1. 训练方法论

### 1.1 四通道严格掩码隔离 U-Net（`MaskedFaceUNet` / `MaskedBodyUNet`）

商业人像精修最核心的工程约束是 **“改该改的，保护区一像素不动”**（例如祛痘与磨皮绝不模糊瞳孔、睫毛、唇纹或背景）。

PixelMaster 的全部部位精修模型采用统一的 **4 通道残差 U-Net 架构**（见 [`train/masked_body_unet.py`](train/masked_body_unet.py) 与 [`train/unet.py`](train/unet.py)）：

- **输入张量**：`[1, 4, H, W]`（`float32`，通道为 `[R, G, B, mask]`，范围 `[0, 1]`，空间尺寸需为 16 的倍数）。
- **输入隔离**：编码器前执行 `rgb_isolated = where(mask > 0, rgb, 0)`，防止掩码外背景纹理通过卷积感受野渗漏进目标区域。
- **输出硬直通**：输出前执行 `out = where(mask > 0, repaired, rgb)`，在数学层面保证 **掩码外 `max_abs_diff == 0.0`**。
- **残差零初始化**：最终输出卷积零初始化（`out = rgb + delta`），Step 0 严格恒等映射，避免早期训练色偏。
- **单端点无级调参**：模型统一训练到 `degree = 100` 满强度目标，运行时仅需缓存单次推理结果并做线性插值 `S + (E - S) * (degree / 100)`，滑块拖动无需重复跑神经网络。

### 1.2 稀疏特征聚焦采样与损失函数

局部精修任务（如祛痘、祛斑、祛皱、手部祛青筋、AI 祛油光）在整张 ROI 中通常只有 1%–8% 的像素发生变化。若使用均匀随机裁剪与普通 L1 损失，模型极易坍缩为恒等映射。

示例训练脚本 [`train/train_masked_feature.py`](train/train_masked_feature.py) 采用三项关键策略：

1. **80% 活跃像素聚焦裁剪**：每次训练有 80% 概率以 `|target - input| > threshold` 的活跃像素为中心随机裁剪（`256×256` 或 `128×128` 稀疏模式），20% 保持均匀裁剪与水平翻转增强。
2. **正负样本混合**：每个数据集混入 10%–25% 无需修改的干净负样本（`target == input`），抑制误修与过平滑。
3. **效应加权 L1 + SSIM 损失**：对活跃变化区域施加高权重（`eff_w = 32.0`），配合 `0.02 * (1 - SSIM)` 维持皮肤微纹理与高频清晰度。

### 1.3 自动化质量门禁与视觉审计

每个模型在导出 ONNX 后必须同时通过以下四项自动门禁与人工拼图检查：

| 检查项 | 通过阈值 |
|---|---|
| 正样本活跃像素误差下降率 (`effect_reduction_pct`) | `>= 30%`（典型达到 `50%–85%`） |
| 干净负样本误修 MAE (`neg_false_pos_mae`) | `< 0.008` |
| 掩码外像素最大绝对误差 (`zero_mask_max_abs`) | `== 0.0`（严格零侵入） |
| PyTorch vs ONNX Runtime 数值一致误差 | `<= 1e-4` |
| 视觉拼图核验 (`contact.jpg` / `eval_contact.jpg`) | 原图 / 目标 / 预测 / `diff × 8` 四列并排目视无色偏、无边界伪影 |

---

## 2. 标准配对数据集目录格式

准备自己的配对精修数据集（例如人工精修前后对比图、合成瑕疵退化对或已有标注管线输出）时，按如下目录结构组织即可直接复用训练脚本：

```text
ml/data/models/<feature_name>/pairs/v1-filtered/
├── inputs/          # 原图 RGB PNG (如 512x512)
│   ├── 00001.png
│   └── ...
├── targets/         # 精修后目标图 RGB PNG (与 inputs 同尺寸同名)
│   ├── 00001.png
│   └── ...
├── masks/           # 灰度允许区域掩码 PNG (0=严格保护, 255=允许修改)
│   ├── 00001.png
│   └── ...
└── manifest.json    # train / val 样本 ID 划分列表
```

`manifest.json` 最小示例：

```json
{
  "feature": "my_retouch_feature",
  "size": 512,
  "mask_kind": "face_skin",
  "train_ids": ["00001", "00002", "..."],
  "val_ids": ["00901", "00902", "..."],
  "val_pos_ids": ["00901", "..."],
  "val_neg_ids": ["00950", "..."]
}
```

---

## 3. 快速上手示例

### 3.1 训练一个 4 通道部位精修模型并导出 ONNX

```bash
# 安装依赖
pip install -e ml/

# 训练单个或多个精修模型（自动评估质量门禁、生成 eval_contact.jpg 并导出 ONNX）
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_masked_feature.py \
  --features qyg \
  --epochs 24 \
  --batch 16 \
  --lr 3e-4 \
  --auto-sparse
```

导出的模型及校验报告（包含 SHA-256 与张量契约）会输出到 `ml/exports/retouch/<feature>.onnx` 与 `<feature>.onnx.export.json`。

### 3.2 自定义网络训练与 ONNX 导出结构

基础网络骨架定义于 [`train/unet.py`](train/unet.py)（3 通道全图残差 U-Net）与 [`train/masked_body_unet.py`](train/masked_body_unet.py)（4 通道 `[RGB + Mask]` 隔离残差 U-Net）。

29 类人体语义解析网络采用 `ConvNeXt-Tiny + UPerNet` 编码-解码结构（输入 `768×1024`，输出 `[1, 29, 1024, 768]` logits），使用 ONNX 兼容的多尺度池化与 Cross-Entropy + Lovász 组合损失在公开人像分割数据集（PPR10K / EasyPortrait / ATR / CIHP）上端到端训练并导出为单文件 FP32 ONNX (`models/custom/body_parsing_convnext29.onnx`)。

---

## 4. 目录索引

| 文件 | 说明 |
|---|---|
| [`train/unet.py`](train/unet.py) | 轻量 3 通道全卷积残差 U-Net 模型定义 |
| [`train/masked_body_unet.py`](train/masked_body_unet.py) | 4 通道 `[RGB + Mask]` 隔离精修 U-Net 模型定义 |
| [`train/train_masked_feature.py`](train/train_masked_feature.py) | 统一的部位精修训练、视觉审计拼图、质量门禁与 ONNX 导出示例脚本 |
| [`tools/ort_smoke.py`](tools/ort_smoke.py) | ONNX Runtime 推理冒烟测试脚本 |
