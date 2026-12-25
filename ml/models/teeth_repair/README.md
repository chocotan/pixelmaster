# `teeth_repair` — AI 牙齿修复 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `teeth_repair` |
| 中文功能 | AI 牙齿修复（齿形/缺口/色泽与齿面质感修复） |
| 所属类别 | 牙齿精修 |
| 通用训练架构 | `GatedRetouchUNetV2`，5 级下采样（`stages=5, base=32`），带显式稀疏编辑门控头；这是自备成对数据的训练配方 |
| 输入张量 | `[N, 4, 512, 512]` `float32`，RGB + mask 范围 `[0,1]` |
| 输出张量 | `[N, 3, 512, 512]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通，展示前裁到 `[0,1]` |
| ONNX 张量名 | `rgb_mask` → `rgb`（INT8 部署候选约 `8.84 MB`） |
| 掩码与合成语义 | 输入掩码 `TeethDilated`（对应训练 `teeth_seg_dil11`），运行时 `.native_hd_roi()` + `MaskSupportOnly` |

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

## 2. 预处理：紧致口部 ROI、掩码与高清管线

- **ROI 约定 `mouth_teeth_rois()` + `.native_hd_roi()`**：避免使用整头 ROI 导致牙齿仅占约 1% 像素而出现模糊。运行时在人物面框内扫描 `Teeth` 语义，先执行闭口守卫（代理像素 `< 12` 或宽高 `< 3×2` 时直接跳过，闭口帧零开销、严格 0 误伤）；有效露齿样本以牙齿中心构造紧致方形裁切，边长 `side = max(bw * 2.4, bh * 3.8, face_span * 0.28)`（形变激活时乘 `1.08`）并夹紧至源图边界，使牙齿稳定占据 `512×512` 输入视野约 40%。同时启用 **`.native_hd_roi()`** 直接从原生高清源图裁切与回贴，保持牙缝与釉质高频锐度。
- **掩码语义 `TeethDilated`**：基于牙齿语义执行膨胀与平滑（`radius=5, blur=4`，对应自备数据 `teeth_seg_dil11`），覆盖齿缘修整所需边界的同时严格隔离唇红与面部皮肤。
- **合成策略 `MaskSupportOnly`**：模型为 5 级 `GatedRetouchUNetV2`（输出端 `mask == 0` 严格直通）；合成端采用 `MaskSupportOnly`，仅由掩码支持域控制作用边界而不二次衰减残差，避免唇缘溢色与牙齿糊化。
- **样本选择**：筛选清晰露齿正样本（涵盖牙渍、牙缝、轻微缺口与齿缘不齐），并保留充足整齐洁净露齿负样本（`target == input`）约束零过修；建议配合高频边缘锐度约束（`--w-edge`）防止牙齿表面被过度平滑。
- **掩码约束**：必须提供同名、同尺寸 `teeth_seg_dil11` 掩码；目标在掩码等于 0 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、口腔边界、色彩空间与负样本后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/teeth_repair/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（紧致口部裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修复强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=牙齿扩展支持区
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留整齐洁净牙齿的负样本（`target == input`），以验收误修与高频保留度。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/teeth_repair/pairs/v1-custom \
  --feature teeth_repair --mask-kind teeth_seg_dil11 --val-ratio 0.08 --check-pixels
```

该脚本检查全部 PNG 的尺寸、ID 对齐和掩码零区；存在同人物/同原图关联样本时，须按来源分组维护 `train` / `val` 划分避免验证泄漏。

## 4. 训练目录、导出与验收

从项目根目录运行 `train_retouch_v3.py`（要求支持 BF16 的 CUDA 环境）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_retouch_v3.py \
  --feature teeth_repair --run-id teeth_repair-v5-custom \
  --data ml/data/models/teeth_repair/pairs/v1-custom:1.0 \
  --gated --stages 5 --base 32 --native-size 512 --crop 512 \
  --w-edge 0.45 --epochs 28 --steps-per-epoch 300 --batch 12 --lr 3e-4 --calibrate-gate
```

训练器自动校验分组零泄漏、保存 EMA 最优权重、导出动态空间尺寸 ONNX 并核验 PyTorch/ONNX 误差 `≤ 1e-4` 及全零掩码严格 `0.0` 直通。本地产物位于 `ml/runs/teeth_repair/<run_id>/`，包含 `ckpt/best.pt`、`teeth_repair.onnx`、`.onnx.export.json`、`evaluation.json` 以及两张对比长图（效果对照与注明放大倍数的像素差图）。审核通过后再另行复制到 `ml/exports/retouch/teeth_repair.onnx`。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
