# `hyq` — 去黑眼圈 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `hyq` |
| 中文功能 | 去黑眼圈 |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | `GatedRetouchUNetV2`（`--gated --rgb-backbone --decoupled-heads`），5 级下采样；自备成对数据的通用训练配方 |
| 输入张量 | `[N, 4, 384, 384]` `float32`，RGB + mask 范围 `[0,1]`（支持 16 倍数动态尺寸） |
| 输出张量 | `[N, 3, 384, 384]` `float32` 原始 RGB 端点；展示前裁到 `[0,1]`，掩码为 0 逐像素直通 |
| ONNX 张量名 | `rgb_mask` → `rgb` |
| 掩码语义 | `skin_face_seg`，定义见 [公共训练说明](../../README.md#成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **CelebAMask-HQ (30K)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | `CelebA-HQ-img/{0..29999}.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：裁剪、背景与输入标签

- **ROI 约定 `undereye_single_eye_384`**：基于 106 人脸关键点按双眼分别裁剪互不重叠的正方形单眼 ROI（以鼻梁中线沿头部主轴切分，保证左右眼框严格不相交；中心沿头部向下法向偏移 `0.22 × inter_eye`，边长 `max(1.00 × inter_eye, 2.20 × max(eye_w_l, eye_w_r))`），同步缩放到 `384×384`。该框型单眼有效宽度约为整头 `512×512` 裁剪的 3 倍，清晰保留睫毛、卧蚕与泪沟纹理。
- **背景与骨干策略**：保留自然 RGB 背景。`--rgb-backbone` 模式仅将 RGB 送入 U-Net 骨干以避免刘海/睫毛/眼镜引起的面部语义掩码空洞形状偏移，同时在输出端严格保持四通道 `rgb_mask` 契约与 `mask == 0` 逐像素硬直通；训练入口不负责检测、分割或生成目标。
- **样本选择**：涵盖血管型（青紫）、色素型（棕褐）与结构阴影型黑眼圈样本，并混入约 25%–30% 无需修饰的干净样本与高彩度腮红/眼妆负样本以防止误提亮或寄生压暗；运行时配合 `UnderEyeRefiner` 与卧蚕保护权重保留自然下睑卧蚕。
- **掩码与权重约束**：必须提供同名、同尺寸掩码（可选连续 `target_w` 门控权重图）；目标在掩码等于 0 的像素必须与输入逐像素一致，且不得产生寄生压暗（`ΔY >= -0.5 u8`）。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/hyq/pairs/v1-custom/
├── input/<id>.png     # 384×384，8-bit RGB，无损 PNG（单眼无重叠 ROI）
├── target/<id>.png    # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png     # 384×384，8-bit 灰度，0=保护，255=可编辑
├── target_w/<id>.png  # 可选：384×384，8-bit 连续编辑门控权重图
└── manifest.json      # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的样本（`target == input`），以检查误修。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/hyq/pairs/v1-custom \
  --feature hyq --mask-kind skin_face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验收

从项目根目录切入 `ml/` 后训练；通用训练器要求支持 BF16 的 CUDA 环境：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_retouch_v3.py \
  --feature hyq --run-id hyq-eye384-v1 \
  --data ml/data/models/hyq/pairs/v1-custom \
  --gated --rgb-backbone --decoupled-heads \
  --native-size 384 --crop 384 --stages 5 --base 32 \
  --epochs 18 --steps-per-epoch 450 --batch 8 --lr 3.5e-4 \
  --clamp-target-to-mask --calibrate-gate \
  --w-gate 0.65 --w-gate-ohem 0.35 --ohem-erode-px 4 \
  --w-delta 0.45 --delta-min -0.04 --delta-max 0.55 --w-delta-reg 0.15 --w-delta-chroma 0.25 \
  --w-non-darken 4.0 --w-dc 1.2 --w-bg 1.6 --w-neg 3.0 --w-hard-inact 0.9 \
  --w-chroma 0.8 --w-edge 0.45 --w-mag 0.50 \
  --aug-rot-deg 25 --aug-scale-min 0.86 --aug-scale-max 1.14 \
  --aug-exp-min 0.72 --aug-exp-max 1.24 --aug-blur-prob 0.15 \
  --aug-flat-neg-prob 0.06 --identity-neg-prob 0.05 --neg-sample-mult 1.25
```

网络使用 SE 注意力、多尺度瓶颈和 EMA；损失包含活跃像素加权 L1、残差方向/幅度、梯度与未修改区域约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出：

- `ml/runs/retouch_v2/hyq-v1/ckpt/best.pt`：验证复合分数最优的 EMA 参数。
- `ml/runs/retouch_v2/hyq-v1/hyq.onnx` 与 `.onnx.export.json`：导出及数值校验报告。
- `ml/runs/retouch_v2/hyq-v1/evaluation.json`、`eval_contact.jpg`：验证指标与五列对比图。
- 需要本地复制时再加 `--publish`，输出到 `ml/exports/retouch/hyq.onnx`；该开关不会上传文件，也不代表质量验收通过。

每次训练使用新的 `--run-name`，避免覆盖本地实验。导出会检查 ONNX 结构、两组动态尺寸、有限数值以及与 PyTorch 的最大误差 `≤ 1e-4`；四通道还检查全零掩码的逐像素直通。验证报告包含方向余弦、残差幅度比、活跃像素 MAE、无需修改样本误差与掩码零区误差。

内置 `eval_contact.jpg` 排列为原图、目标、预测、目标差值、预测差值，最多展示 6 个有明显变化的验证样本。完整人工验收另外保留两张长图：原图 / 新模型 / 自备目标，以及原图和两者的逐像素差值；必须另看无需修改样本和完整验证集。三通道无掩码硬保护，四通道掩码零区误差应为 0；其余阈值由任务验证集确定。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
