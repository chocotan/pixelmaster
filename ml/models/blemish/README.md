# `blemish` — 面部祛痘祛斑 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `blemish` |
| 中文功能 | 面部祛痘祛斑 |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | `RetouchUNetV2`，5 级下采样（`--stages 5 --base 32 --in-ch 4`）；蒸馏自成对精修目标 |
| 输入张量 | `[N, 4, 1024, 1024]` `float32`（支持动态 32 倍数尺寸），RGB + `skin_face_seg` 软掩码，范围 `[0,1]` |
| 输出张量 | `[N, 3, 1024, 1024]` `float32` 原始 RGB 端点；展示前裁到 `[0,1]` |
| ONNX 张量名 | `rgb_mask` → `rgb` |
| 掩码语义 | `skin_face_seg`（与运行期 `FaceSkin = [1, 2, 8, 9]` 软皮肤区域一致），定义见 [公共训练说明](../../README.md#成对数据与掩码约定) |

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

- **ROI 约定 `head_1.4x`**：以人脸/头部为中心的方形裁剪（`1.4×` head ROI，`self.heads`），保留完整额头、鼻部与脸颊区域，输入、目标与掩码使用同一几何变换并同步缩放到 `1024×1024`。
- **背景策略**：保留自然 RGB 上下文。四通道网络读取完整 RGB 与面部皮肤软掩码 `rgb_mask`，在掩码为 0 的区域直接直通原图。
- **样本选择**：覆盖多源高清人像与多样肤色/光线（FFHQ、PPR10K、CelebAMask-HQ、EasyPortrait、LaPa），兼顾痘印、斑点与无需修改的干净皮肤样本；需单独保留含痣与浓密上下睫毛的保护样本，确保常规祛斑祛痘不误伤原生痣与睫毛（原生痣统一交由独立 `quzhi` 开关控制）。
- **多头变体与保护建议（`blemish_multihead`）**：6 通道多头版本采用 `[N, 4, 512, 512] -> [N, 6, 512, 512]` 接口（`rgb_mask -> rgb_masks`，前 3 通道为修复 RGB，后 3 通道为综合/祛痘/祛斑定位掩码），训练时结合显式稀疏门控、痣区与睫毛边缘难负保护损失以及运行期眼缘/睫毛保护蒙版（`BlemishEyeSafe`），导出前推荐采用 FP16 常量折叠并核验干净皮肤零偏置、痣保留与睫毛保留门槛。
- **掩码约束**：使用与运行期 `face_parsing_segnext22.onnx` 一致的 `FaceSkin` 软掩码（`[1, 2, 8, 9]`，排除眼耳唇眉发与颈部），保护五官边缘、毛发与背景。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/blemish/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG
├── target/<id>.png  # 同名同尺寸的成对精修目标（100% 强度）
├── masks/<id>.png   # 512×512，8-bit 灰度软掩码（skin_face_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的样本（`target == input`），以检查误修。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/blemish/pairs/v1-custom \
  --feature blemish --mask-kind skin_face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验收

从项目根目录切入 `ml/` 后训练；通用训练器要求支持 BF16 的 CUDA 环境（使用 `--native-size 1024 --crop 512 --wide-exposure-aug --effect-crop-prob 0.70` 兼顾高分辨率精细瑕疵/鼻尖高光与宽曝光稳健性）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature blemish --run-name blemish-v2-hd1024 \
  --sources data/models/blemish/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 1024 --crop 512 \
  --mask-kind skin_face_seg --epochs 40 --steps-per-epoch 600 \
  --batch 6 --lr 3e-4 --act-thr-u8 2.5 --effect-crop-prob 0.70 \
  --w-bg 0.75 --w-neg 1.00 --wide-exposure-aug --workers 6
```

网络使用 SE 注意力、多尺度瓶颈和 EMA；损失包含活跃像素加权 L1、残差方向/幅度、梯度与未修改区域约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出：

- `ml/runs/retouch_v2/blemish-v1/ckpt/best.pt`：验证复合分数最优的 EMA 参数。
- `ml/runs/retouch_v2/blemish-v1/blemish.onnx` 与 `.onnx.export.json`：导出及数值校验报告。
- `ml/runs/retouch_v2/blemish-v1/evaluation.json`、`eval_contact.jpg`：验证指标与五列对比图。
- 需要本地复制时再加 `--publish`，输出到 `ml/exports/retouch/blemish.onnx`；该开关不会上传文件，也不代表质量验收通过。

每次训练使用新的 `--run-name`，避免覆盖本地实验。导出会检查 ONNX 结构、两组动态尺寸、有限数值以及与 PyTorch 的最大误差 `≤ 1e-4`；四通道还检查全零掩码的逐像素直通。验证报告包含方向余弦、残差幅度比、活跃像素 MAE、无需修改样本误差与掩码零区误差。

内置 `eval_contact.jpg` 排列为原图、目标、预测、目标差值、预测差值，最多展示 6 个有明显变化的验证样本。完整人工验收另外保留两张长图：原图 / 新模型 / 自备目标，以及原图和两者的逐像素差值；必须另看无需修改样本和完整验证集。三通道无掩码硬保护，四通道掩码零区误差应为 0；其余阈值由任务验证集确定。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
