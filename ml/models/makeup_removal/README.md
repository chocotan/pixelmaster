# `makeup_removal` — 妆容减淡 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `makeup_removal` |
| 中文功能 | 妆容减淡（面部彩妆自然淡化 / 卸妆还原） |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | 5 级 4 通道残差 U-Net（`RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本配备解耦残差/门控精修子头与连续稀疏编辑门控）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,733` 字节（约 `8.84 MB`，SHA-256 `1690530ea192…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `heads`（`1.40×`）+ `Sem::AllFace` + `MaskMode::MakeupRemoval`（对应全脸支持区 `face_seg`）+ `gain = 1.00`，定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **CelebAMask-HQ (30K)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | `CelebA-HQ-img/{0..29999}.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：全脸支持区掩码、宽曝光增强与解耦门控

- **ROI 约定 `heads`（`face_head 1.40×`）**：以面部语义框为中心的方形裁剪，扩展比例 `1.40×`（形变激活时 `1.55×`），完整覆盖眉眼、面颊、口唇与修容轮廓。输入、目标与掩码使用同一裁剪变换并全视野同步缩放至 `512×512`（`crop = 512`）。
- **掩码语义 `Sem::AllFace` + `MaskMode::MakeupRemoval`**：以全脸语义 `Sem::AllFace` 作为可编辑域（覆盖眉妆、眼影、眼线、睫毛、腮红、修容、唇妆与面饰），仅严格排除膨胀后的眼白（`EyeWhite`）、虹膜（`Iris`）、牙齿（`Teeth`）、口腔（`OralCavity`）、头发（`Hair`）及眼裂保护区（闭眼时自动扩大眼裂保护半径，防止眼睑边界误改）；运行时不施加 `makeup_protection()` 衰减并在管线 `EXEC_ORDER_IDS` 中位于 `Lk` 之后执行，确保卸妆效果不被妆容保护逻辑回退。
- **宽曝光增强与解耦门控**：四通道网络读取完整 RGB 上下文并在输出端对 `mask == 0` 执行 `torch.where(mask > 0, pred, rgb)` 严格直通；现役部署版本配备解耦残差/门控精修子头，并在训练时采用 **宽曝光增强 `[0.55, 1.25]`**（覆盖低调暗光影棚至高亮自然光曝光）配合强色度一致性、纯色负样本与零直流偏置约束，消除暗调人像的卸妆盲区，同时保持素颜肤色零漂移。
- **样本选择**：涵盖日常淡妆、浓郁彩妆、唇彩、眼妆、腮红、修容与面饰正样本，按人物/原图分组混入充足素颜人像负样本（`target == input`）及纯色平滑皮肤负样本；目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/makeup_removal/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（面部对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整妆容减淡强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=全脸可编辑支持区（扣除眼球/牙齿/口腔/头发）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留充足素颜负样本（`target == input`），以验收素颜零误修与纯色皮肤零偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/makeup_removal/pairs/v1-custom \
  --feature makeup_removal --mask-kind face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature makeup_removal --run-name makeup_removal-v4-custom \
  --sources data/models/makeup_removal/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind face_seg \
  --epochs 28 --steps-per-epoch 300 --batch 12 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、色度与边缘细节及未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/makeup_removal.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `2.01e-7`；INT8 vs FP32 `PSNR = 102.17 dB`、`max_diff = 0.3179 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.1079 u8` | 旧基线直流偏置 `0.1918 u8`、最大伪影 `8.1065 u8` |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 52.22%`、`whole_drop = 39.66%`、`mag_ratio = 0.880`、`cos = 0.8826`、`hf_ratio = 0.861` | 较旧基线 `act_drop = -9.81%`、`whole_drop = -20.92%`、`mag_ratio = 0.221`、`cos = -0.2151` 大幅提升；非活跃误改 `inact3 = 2.47%`（旧 `3.68%`），负例误改 `neg_px3 = 0.4178%`（旧 `4.7788%`，负例中位最大误差 `0.09 u8`，旧 `18.51 u8`） |
| 真实多角度人像复核（`23` 张人脸） | 方向余弦 `0.8530`；残差幅值比 `0.768` | 旧基线幅值比 `0.187` |
| 推理延迟（CUDA） | `5.31 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
