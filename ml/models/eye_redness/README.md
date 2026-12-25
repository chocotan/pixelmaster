# `eye_redness` — 眼部去红血丝 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `eye_redness` |
| 中文功能 | 眼部去红血丝 |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | `RetouchUNetV2`，4 级下采样；这是自备成对数据的训练配方 |
| 输入张量 | `[N, 3, 256, 256]` `float32`，RGB 范围 `[0,1]` |
| 输出张量 | `[N, 3, 256, 256]` `float32` 原始 RGB 端点；展示前裁到 `[0,1]` |
| ONNX 张量名 | `input` → `output` |
| 掩码语义 | `none`，定义见 [公共训练说明](../../README.md#成对数据与掩码约定) |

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

- **ROI 约定 `eye_roi`（`2.0 * rad` + `.native_hd_roi()`）**：左右眼分别以检测/106 关键点导出的眼部中心 `[cx, cy]` 与眼部半径 `rad` 为基准，按半径 **`2.0 * rad`**（边长 `4.0 * rad`）作方形裁剪并同步缩放到 `256×256`（与 `eye_whiten`、`eyelid_enhance` 统一对齐）；运行时启用 **`.native_hd_roi()`**，直接从原生高清源图裁切输入并回贴高清残差，避免预览缩放抹平微细红血丝。同一原图的两眼必须划入同一数据分区。
- **三通道 RGB 策略与管线保护**：本模型采用 **3 通道 RGB ABI**（`input [N, 3, 256, 256]` → `output [N, 3, 256, 256]`），网络自身读取完整 RGB 上下文且不接收第 4 通道掩码；推理与合成阶段由管线侧 `MaskMode::EyeSclera`（仅允许可见巩膜区，扣除脸部皮肤/头发/眉毛/背景并叠加虹膜核平滑过渡保护）保障虹膜与眼睑零溢色。训练入口不负责检测、分割或生成目标。
- **样本选择**：高红血丝眼部在通用人脸集中占比较低，建议过滤仅保留存在明显巩膜红丝的眼部正样本与干净眼白负样本，并保持整张 `256×256` 眼部视野（`--crop 256`）避免局部裁剪丢失巩膜定位。
- **保护约束**：因网络本身无掩码输入通道，训练目标在虹膜、睫毛、眼睑及周边皮肤区域必须与输入保持逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/eye_redness/pairs/v1-custom/
├── input/<id>.png   # 256×256，8-bit RGB，无损 PNG
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的干净眼白样本（`target == input`），以检查误修并验证非巩膜区域无溢色。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/eye_redness/pairs/v1-custom \
  --feature eye_redness --mask-kind none --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验收

从项目根目录切入 `ml/` 后训练；通用训练器要求支持 BF16 的 CUDA 环境：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature eye_redness --run-name eye_redness-v1 \
  --sources data/models/eye_redness/pairs/v1-custom:1.0 \
  --in-ch 3 --base 32 --stages 4 --native-size 256 --crop 256 --mask-kind none --epochs 32 --steps-per-epoch 200 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈和 EMA；损失包含活跃像素加权 L1、残差方向/幅度、梯度与未修改区域约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出：

- `ml/runs/retouch_v2/eye_redness-v1/ckpt/best.pt`：验证复合分数最优的 EMA 参数。
- `ml/runs/retouch_v2/eye_redness-v1/eye_redness.onnx` 与 `.onnx.export.json`：导出及数值校验报告。
- `ml/runs/retouch_v2/eye_redness-v1/evaluation.json`、`eval_contact.jpg`：验证指标与五列对比图。
- 需要本地复制时再加 `--publish`，输出到 `ml/exports/retouch/eye_redness.onnx`；该开关不会上传文件，也不代表质量验收通过。

每次训练使用新的 `--run-name`，避免覆盖本地实验。导出会检查 ONNX 结构、两组动态尺寸、有限数值以及与 PyTorch 的最大误差 `≤ 1e-4`；四通道还检查全零掩码的逐像素直通。验证报告包含方向余弦、残差幅度比、活跃像素 MAE、无需修改样本误差与掩码零区误差。

内置 `eval_contact.jpg` 排列为原图、目标、预测、目标差值、预测差值，最多展示 6 个有明显变化的验证样本。完整人工验收另外保留两张长图：原图 / 新模型 / 自备目标，以及原图和两者的逐像素差值；必须另看无需修改样本和完整验证集。三通道无掩码硬保护，四通道掩码零区误差应为 0；其余阈值由任务验证集确定。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
