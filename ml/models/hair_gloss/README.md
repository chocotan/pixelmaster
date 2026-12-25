# `hair_gloss` — 头发光泽 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `hair_gloss` |
| 中文功能 | 头发光泽 |
| 所属类别 | 头发精修 |
| 通用训练架构 | `HairGlossUNetV3`，6 级下采样（512→8 全局感受野）单通道无色差残差网络；这是自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练尺寸 `512×512`，动态尺寸须满足 `spatial_multiple = 64` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通，展示前裁到 `[0,1]` |
| ONNX 张量名 | `rgb_mask` → `rgb`（INT8 部署候选约 `9.09 MB`） |
| 掩码与合成语义 | 输入掩码 `hair_seg`，运行时混合策略 `MaskSupportOnly`，定义见 [公共训练说明](../../README.md#成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：裁剪、背景与输入标签

- **ROI 约定（非正方形完整头发 `hair_gloss_rois()`）**：基于人物头发语义边界框四边外扩 `0.20 × bw`（形变激活时 `0.25 × bw`），若长宽比超过 `2.0` 则对称扩展短边将长宽比夹紧至 `<= 2.0`；每人保持单个完整头发 ROI，避免压缩长发或截断头顶高光环。训练与推理使用一致裁剪，缩放到全视野 `512×512`（`crop = 512`，不做局部随机裁切，以保留 6 级下采样所需的全局发冠上下文）；动态尺寸推理时宽高须为 `64` 的整数倍（`spatial_multiple = 64`）。
- **网络与无色差残差**：现役部署架构为 6 级下采样（512→256→128→64→32→16→8 + `MultiScaleBottleneck`）的 `HairGlossUNetV3`（[train_hair_gloss_v3.py](../../train/train_hair_gloss_v3.py)）。主干内部将 RGB 与 mask 映射至 `[-1, 1]`，末端精修块拼接原始 `[rgb, mask]` 跳接并预测 **1 通道无色差（achromatic）亮度残差**，在保留单根发丝微纹理的同时杜绝色偏；输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 硬直通。
- **合成策略 `MaskSupportOnly`**：运行时合成端仅把掩码当作支持域门控，不再将软掩码二次乘到预测残差上，防止高光带幅值衰减。
- **样本选择**：涵盖黑发、深棕、浅棕、长发与短发等多种发色和发型，覆盖完整头顶高光环与垂发质感；保留少量零掩码/无变化负样本以约束保护区零泄漏。
- **掩码约束**：必须提供同名、同尺寸 `hair_seg` 掩码；目标在掩码等于 0 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/hair_gloss/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=可编辑
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的样本（`target == input`），以检查误修。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/hair_gloss/pairs/v1-custom \
  --feature hair_gloss --mask-kind hair_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验收

从项目根目录运行 `train_hair_gloss_v3.py`（要求支持 BF16 的 CUDA 环境）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_hair_gloss_v3.py \
  --run-id hair_gloss-v3-custom \
  --data ml/data/models/hair_gloss/pairs/v1-custom \
  --base 32 --epochs 32 --steps-per-epoch 350 --batch 10 --lr 3.5e-4
```

`HairGlossUNetV3` 使用 6 级 `ResSEBlock`、8×8 `MultiScaleBottleneck`、单通道无色差残差精修头与 EMA；损失联合高光加权活跃 L1、每图活跃幅值匹配、方向余弦与多尺度（1×/2×/4×）梯度锐度损失（不使用会截断连续高光带的稀疏瑕疵门控）。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出：

- `ml/runs/hair_gloss/<run_id>/ckpt/best.pt`：验证复合分数最优的 EMA 参数。
- `ml/runs/hair_gloss/<run_id>/hair_gloss.onnx` 与 `hair_gloss.onnx.export.json`：导出及数值校验报告（记录 `spatial_multiple = 64`、动态尺寸校验与零掩码直通检查）。
- `ml/runs/hair_gloss/<run_id>/evaluation.json` 与两张对比长图（效果对照与注明放大倍数的像素差图）。
- 检查通过后另行复制到 `ml/exports/retouch/hair_gloss.onnx`；训练脚本不会覆盖既有导出候选。

每次训练使用新的 `--run-name`，避免覆盖本地实验。导出会检查 ONNX 结构、两组动态尺寸、有限数值以及与 PyTorch 的最大误差 `≤ 1e-4`；四通道还检查全零掩码的逐像素直通。验证报告包含方向余弦、残差幅度比、活跃像素 MAE、无需修改样本误差与掩码零区误差。

内置 `eval_contact.jpg` 排列为原图、目标、预测、目标差值、预测差值，最多展示 6 个有明显变化的验证样本。完整人工验收另外保留两张长图：原图 / 新模型 / 自备目标，以及原图和两者的逐像素差值；必须另看无需修改样本和完整验证集。三通道无掩码硬保护，四通道掩码零区误差应为 0；其余阈值由任务验证集确定。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
