# `qyg` — 面部去油光 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `qyg` |
| 中文功能 | 面部去油光 |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | `RetouchUNetV2`，5 级下采样（`--stages 5 --base 32 --in-ch 4`）；这是自备成对数据的训练配方 |
| 输入张量 | `[N, 4, 512, 512]` `float32`，RGB + mask 范围 `[0,1]` |
| 输出张量 | `[N, 3, 512, 512]` `float32` 原始 RGB 端点；展示前裁到 `[0,1]` |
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

- **ROI 约定 `face_head`**：以头部为中心的方形裁剪，保留完整五官与轮廓，参考头部框扩展 1.35 倍。输入、目标与掩码必须使用同一个裁剪变换，再同步缩放到 `512×512`。
- **背景策略**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，只在输出端对掩码为 0 的像素硬直通；训练入口不负责检测、分割或生成目标。
- **样本选择**：覆盖多域高清人像的油光、汗光与闪光灯反光样本，同时加入正常高亮漫反射皮肤作为无需修改的难负样本；目标构建建议采用软膝盖哑光底噪归零曲线（极低权重哑光区严格保持原图不变，中高油光区完整保留压光与肤色彩度回补）。
- **门控与增强建议**：采用带显式稀疏编辑门控与独立残差/门控精修子头的 5 级 U-Net（保持 `[N, 4, 512, 512] -> [N, 3, 512, 512]` 相同 ONNX 接口），对门控分支与解耦哑光残差分支分别施加连续权重监督、腐蚀边界哑光区 OHEM、显式彩度恢复约束，并叠加亮漫反射难负样本与多尺度/低清模糊/宽曝光增强；导出前核验 INT8 常量折叠一致性与纯色哑光皮肤零漂移。
- **掩码约束**：必须提供同名、同尺寸掩码；目标在掩码等于 0 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/qyg/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=可编辑
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的样本（`target == input`），以检查误修。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/qyg/pairs/v1-custom \
  --feature qyg --mask-kind skin_face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验收

从项目根目录切入 `ml/` 后训练；通用训练器要求支持 BF16 的 CUDA 环境：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature qyg --run-name qyg-v5 \
  --sources data/models/qyg/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 384 \
  --mask-kind skin_face_seg --epochs 40 --steps-per-epoch 500 \
  --batch 16 --lr 3e-4 --act-thr-u8 3.0 --effect-crop-prob 0.50 \
  --w-bg 0.85 --w-neg 1.00 --darken-only-penalty 0.25 \
  --wide-exposure-aug --workers 8
```

网络使用 SE 注意力、多尺度瓶颈和 EMA；损失包含活跃像素加权 L1、残差方向/幅度、梯度与未修改区域约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出：

- `ml/runs/retouch_v2/qyg-v1/ckpt/best.pt`：验证复合分数最优的 EMA 参数。
- `ml/runs/retouch_v2/qyg-v1/qyg.onnx` 与 `.onnx.export.json`：导出及数值校验报告。
- `ml/runs/retouch_v2/qyg-v1/evaluation.json`、`eval_contact.jpg`：验证指标与五列对比图。
- 需要本地复制时再加 `--publish`，输出到 `ml/exports/retouch/qyg.onnx`；该开关不会上传文件，也不代表质量验收通过。

每次训练使用新的 `--run-name`，避免覆盖本地实验。导出会检查 ONNX 结构、两组动态尺寸、有限数值以及与 PyTorch 的最大误差 `≤ 1e-4`；四通道还检查全零掩码的逐像素直通。验证报告包含方向余弦、残差幅度比、活跃像素 MAE、无需修改样本误差与掩码零区误差。

内置 `eval_contact.jpg` 排列为原图、目标、预测、目标差值、预测差值，最多展示 6 个有明显变化的验证样本。完整人工验收另外保留两张长图：原图 / 新模型 / 自备目标，以及原图和两者的逐像素差值；必须另看无需修改样本和完整验证集。三通道无掩码硬保护，四通道掩码零区误差应为 0；其余阈值由任务验证集确定。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
