# `sypt` — 祛双眼皮贴（含左/右） 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `sypt` |
| 中文功能 | 祛双眼皮贴（含左/右眼独立强度） |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | `GatedRetouchUNetV2`，5 级下采样（`stages=5, base=32`），带显式稀疏编辑门控头；这是自备成对数据的训练配方 |
| 输入张量 | `[N, 4, 512, 512]` `float32`，RGB + mask 范围 `[0,1]` |
| 输出张量 | `[N, 3, 512, 512]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通，展示前裁到 `[0,1]` |
| ONNX 张量名 | `rgb_mask` → `rgb`（INT8 部署候选约 `8.84 MB`） |
| 掩码与合成语义 | 运行时 `MaskMode::UpperEyelidOnly` + `MaskSupportOnly`（左右通道无 `/0.80` 放大），定义见 [公共训练说明](../../README.md#成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **CelebAMask-HQ (30K)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | `CelebA-HQ-img/{0..29999}.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：裁剪、背景与掩码约定

- **ROI 约定 `face_head 1.40×`**：以头部语义框为中心的方形裁剪，扩展比例 `1.40×`（形变激活时 `1.55×`），保留完整双侧上眼睑与周边皮肤上下文。输入、目标与掩码使用同一裁剪变换并同步缩放至 `512×512`。
- **掩码语义 `UpperEyelidOnly`**：运行时严格将可编辑支持域限定在双侧上眼睑弧带（位于左右眼中心上方，水平 `|dx| ≤ 1.55r`、纵向 `[-1.45r, +0.18r]` 平滑过渡），并硬排除 `Eyes`、`EyeWhite`、`Iris` 与 `Brows`，确保口周、鼻部、脸颊与眼球零泄漏。
- **合成策略 `MaskSupportOnly`**：网络采用 `GatedRetouchUNetV2`（5 级 SE + `MultiScaleBottleneck` + 稀疏 `gate_head` 与 `C¹` smoothstep 死区校准），输出端对 `mask == 0` 严格直通；运行时左右眼独立通道与主滑块均采用 `MaskSupportOnly`（不执行 `/0.80` 除法放大，也不对软掩码做二次乘法衰减），保证去除幅值准确且边界自然。
- **样本选择**：涵盖蕾丝、哑光、半透明及反光双眼皮贴正样本，同时必须混入充足无双眼皮贴的干净裸眼睑与眼妆负样本（`target == input`），以抑制自然双眼皮褶皱被误抹平。
- **掩码约束**：必须提供同名、同尺寸 8-bit 灰度掩码；目标在掩码等于 0 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/sypt/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=上眼睑可编辑支持区
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留充足无需修改的裸眼睑负样本（`target == input`），以验收误修率。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/sypt/pairs/v1-custom \
  --feature sypt --mask-kind skin_face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查全部 PNG 的尺寸、ID 对齐和掩码零区，发现异常即停止；存在同人物/同原图关联样本时，须按来源分组维护 `train` / `val` 划分避免验证泄漏。

## 4. 训练目录、导出与验收

从项目根目录运行 `train_retouch_v3.py`（要求支持 BF16 的 CUDA 环境）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_retouch_v3.py \
  --feature sypt --run-id sypt-v5-custom \
  --data ml/data/models/sypt/pairs/v1-custom:1.0 \
  --gated --stages 5 --base 32 --native-size 512 --crop 512 \
  --epochs 28 --steps-per-epoch 300 --batch 12 --lr 3e-4 --calibrate-gate
```

训练器自动执行按来源分组的零泄漏检查、EMA 更新、活跃区与负样本零误改联合损失及门控死区校准；本地输出位于 `ml/runs/sypt/<run_id>/`，包含 `ckpt/best.pt`、`sypt.onnx`、`.onnx.export.json`、`evaluation.json` 以及两张对比长图（效果对照与注明放大倍数的像素差图）。导出检查 ONNX 结构、动态空间尺寸、与 PyTorch 的最大误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；审核通过后再另行复制到 `ml/exports/retouch/sypt.onnx`。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
