# `face_mole` — 去痣 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `face_mole` |
| 中文功能 | 去痣 |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | `GatedRetouchUNetV2`（双头门控 `RetouchUNetV2`，5 级下采样 `--stages 5 --base 32`） |
| 输入张量 | `[N, 4, 768, 768]` `float32`（支持动态 32 倍数尺寸），RGB + `skin_face_seg` 软掩码，范围 `[0,1]` |
| 输出张量 | `[N, 3, 768, 768]` `float32` 原始 RGB 端点；展示前裁到 `[0,1]` |
| ONNX 张量名 | `rgb_mask` → `rgb` |
| 掩码语义 | `skin_face_seg`（与运行期 `FaceSkin = [1, 2, 8, 9]` 一致），定义见 [公共训练说明](../../README.md#成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **CelebAMask-HQ (30K)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | `CelebA-HQ-img/{0..29999}.jpg` |
| **EasyPortrait** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/` | `images/*/*.jpg` |
| **PPR10K** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/` | `source/*.tif` |
| **LaPa** | https://github.com/JDAI-CV/lapa-dataset | `ml/data/shared/lapa/` | `*/images/*.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：裁剪、背景与输入标签

- **ROI 约定 `head_1.4x`**：以人脸/头部为中心的方形裁剪（`1.4×` head ROI，与运行期 `self.heads` 及高清原生 ROI 一致），保留完整五官与面部上下文。输入、目标与掩码使用同一几何变换，并在训练/推理时同步缩放到 `768×768`。
- **背景策略**：保留自然 RGB 上下文。四通道网络输入端不置黑背景 RGB（完整保留眼/眉/唇/鼻孔/胡须上下文，便于区分真痣与鼻孔/睫毛/胡茬），仅在输出端对掩码为 0 的像素执行 `torch.where` 精确直通；训练入口不负责检测、分割或生成目标。
- **样本与五官核心保护**：目标掩码须保护鼻孔内芯、眼球/睫毛线、眉芯和唇内，同时保持眼周泪痣、嘴角痣与鼻梁皮肤可编辑；训练集应包含约 25%–30% 的无痣难负样本（含重胡须/胡茬、粗毛孔、雀斑/红痘、深皱纹及已修复人脸的幂等负样本）。
- **掩码约束**：必须提供同名、同尺寸 `skin_face_seg` 掩码；目标在掩码等于 0 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/face_mole/pairs/v3-custom/
├── input/<id>.png         # 768×768 或 1024×1024，8-bit RGB，无损 PNG
├── target/<id>.png        # 同名同对齐的用户自备目标（100% 去痣合成图）
├── masks/<id>.png         # 8-bit 灰度，0=保护，255=可编辑（skin_face_seg）
├── mole_mask/<id>.png     # 768×768，8-bit 灰度稀疏真痣概率掩码（负样本全 0）
├── repair_patch/<id>.png  # 768×768，仅正样本：真痣及周边窄环的洁净皮肤参考（区外置 0）
└── manifest.json          # 仅在本地生成，含分组不重叠的 train/val、val_positives/val_negatives 与 items
```

保留无需修改的难负样本（`target == input` 且 `mole_mask` 全 0），以压制胡茬、毛孔、雀斑与五官边缘的误修。

## 4. 训练目录、导出与验收

在支持 BF16 的 CUDA 环境中运行通用双头门控训练器：

```bash
CUDA_VISIBLE_DEVICES=<GPU_UUID> python3 ml/train/train_quzhi_gated.py \
  --feature face_mole --run-name face_mole-v3-gated-hd768 \
  --data-dir ml/data/models/face_mole/pairs/v3-custom \
  --base 32 --stages 5 --native-size 768 --crop 512 \
  --epochs 36 --steps-per-epoch 320 --batch 8 --lr 3e-4 \
  --pos-sample-ratio 0.72 --effect-crop-prob 0.80 \
  --ohem-k 256 --tversky-alpha 0.65 --tversky-beta 0.35 \
  --eval-interval 4 --workers 4
```

网络包含共享 5 级 SE + 多尺度空洞瓶颈 U-Net、稀疏痣检测头 `prob_head`（Focal BCE + 逐图难负样本 OHEM Top-K BCE + Precision 偏置 Soft Tversky 损失）和局部皮肤修复头 `repair_head`（仅在真痣与周边窄环监督 L1 + Sobel 梯度），并内置经验证集标定的 C1 `smoothstep` 死区门控与输出端零掩码精确直通。

本地输出位于 `ml/runs/quzhi_gated/<run_name>/`：

- `ckpt/best.pt` / `ckpt/last.pt`：验证综合指标最优的 EMA 参数与断点恢复检查点。
- `face_mole.onnx` 与 `face_mole.onnx.export.json`：导出权重、门控标定参数与多尺寸数值校验报告（PyTorch 误差 `≤ 1e-4`、全零掩码精确 `0.0`）。
- `evaluation.json`、`eval_compare.jpg`、`eval_diff6x.jpg`、`eval_neg_worst_diff8x.jpg`：逐数据集验证指标、双长图对比（原图 / 新模型 / 目标，及 6× 像素变化）与最差负样本诊断图。
- 需本地复制为部署候选时再确认质量并执行量化一致性校验与发布；发布开关不会上传文件，也不替代人工视觉验收。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
