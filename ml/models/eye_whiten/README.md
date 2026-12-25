# `eye_whiten` — 眼白净化 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `eye_whiten` |
| 中文功能 | 眼白净化（亮白巩膜、改善发黄浑浊） |
| 所属类别 | 眼睛增强 |
| 通用训练架构 | `RetouchUNetV2`，4 级下采样；这是自备成对数据的训练配方 |
| 输入张量 | `[N, 3, 256, 256]` `float32`，RGB 范围 `[0,1]` |
| 输出张量 | `[N, 3, 256, 256]` `float32` 原始 RGB 端点；展示前裁到 `[0,1]` |
| ONNX 张量名 | `input` → `output`（部署体积约 `6.32 MB`） |
| 掩码与高清约定 | 网络输入 `none`（3 通道 RGB）；运行时启用 `MaskMode::EyeSclera`（含虹膜核保护）+ `.native_hd_roi()` |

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

## 2. 预处理：单眼 ROI、高清回贴与巩膜保护

- **ROI 约定（单眼 `2.0 * rad` + `.native_hd_roi()`）**：左右眼分别以检测/106 关键点导出的眼部中心 `[cx, cy]` 与眼部半径 `rad` 为基准，按半径 **`2.0 * rad`**（边长 `4.0 * rad`）作方形裁剪并同步缩放至 `256×256`（与 `eye_redness`、`eyelid_enhance` 保持统一视角）。运行时启用 **`.native_hd_roi()`**，直接从原生高清源图裁切输入并将预测残差回贴到高清图层，避免预览重采样引入虹膜边缘晕染。同一原图的两眼必须划入同一数据分区。
- **三通道 RGB ABI 与 `EyeSclera` 保护**：网络接收 3 通道 RGB 上下文（`input` → `output`），无第 4 通道掩码输入；推理与合成阶段由管线侧 **`EyeSclera`** 限定仅在可见巩膜区生效（硬排除面部皮肤、头发、眉毛与背景），并叠加虹膜核心平滑过渡保护（`iris_core`），确保零虹膜污染、零眼睑溢色。
- **样本选择**：覆盖室内暖光、偏黄暗沉、轻微血丝与干净白皙眼白样本；保持完整 `256×256` 视野（`--crop 256`），使网络准确分辨巩膜与虹膜/高光点。
- **保护约束**：因网络输入不含掩码，训练目标在虹膜、瞳孔、睫毛、眼睑及眼周皮肤像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/eye_whiten/pairs/v1-custom/
├── input/<id>.png   # 256×256，8-bit RGB，无损 PNG
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整净化强度
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的干净眼白负样本（`target == input`），以检查误修与保护区一致性。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/eye_whiten/pairs/v1-custom \
  --feature eye_whiten --mask-kind none --val-ratio 0.08 --check-pixels
```

该脚本检查全部图像尺寸与 ID 对齐；存在同原图左右眼或同人物关联样本时，须按来源分组维护 `train` / `val` 划分避免验证泄漏。

## 4. 训练目录、导出与验收

从项目根目录切入 `ml/` 后训练；通用训练器要求支持 BF16 的 CUDA 环境：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature eye_whiten --run-name eye_whiten-v1 \
  --sources data/models/eye_whiten/pairs/v1-custom:1.0 \
  --in-ch 3 --base 32 --stages 4 --native-size 256 --crop 256 --mask-kind none \
  --epochs 32 --steps-per-epoch 200 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、方向余弦、残差幅度、梯度与未修改区约束。本地输出位于 `ml/runs/retouch_v2/<run_name>/`，包含 `ckpt/best.pt`、`eye_whiten.onnx`、`.onnx.export.json`、`evaluation.json` 与 `eval_contact.jpg`。导出校验 ONNX 结构、动态尺寸与 PyTorch 最大误差 `≤ 1e-4`；完整人工验收另须生成原图/模型/目标长图与放大像素差图，重点核查虹膜边缘、眼白自然度及干净样本零误改，审核通过后再另行部署。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
