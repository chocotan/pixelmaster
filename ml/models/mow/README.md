# `mow` — 去木偶纹 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `mow` |
| 中文功能 | 去木偶纹（嘴角向两侧下颌延伸的木偶纹与口周下垂折痕淡化，保留自然口角轮廓与肌肤纹理） |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | 5 级 4 通道残差 U-Net（`RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本配备解耦残差/门控精修子头与门控死区校准）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,733` 字节（约 `8.84 MB`，SHA-256 `27581a58194a…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `wrinkle_head_rois()`（`1.26×`，`FOOTPRINT_MOUTH_CHEEK`）+ `Sem::FaceSkin`（对应训练掩码 `skin_face_seg`）+ `StandardLinear` + `MarionetteZoneRefiner`（鼻底至下颌缘木偶纹解剖区门控与发丝重叠抑制，`gain = 1.00`），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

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

## 2. 预处理：紧密皱纹面部 ROI、木偶纹门控与零直流偏置

- **ROI 约定 `wrinkle_head_rois()`**：针对面部细纹任务构建的紧密头部方形裁剪，基于面部语义框外扩 `1.26×`（形变激活时 `1.30×`），完整覆盖鼻底、嘴角、下巴及两侧下颌过渡区并提升细纹有效分辨率。输入、目标与掩码使用同一裁剪变换并全视野同步缩放至 `512×512`（`crop = 512`）。
- **掩码语义 `Sem::FaceSkin`（`skin_face_seg`）与 `MarionetteZoneRefiner`**：覆盖面部可见皮肤并严格排除口唇、牙齿、口腔、眼眉与头发；运行时在 `StandardLinear` 合成与 `FOOTPRINT_MOUTH_CHEEK` 形变足迹下叠加 `MarionetteZoneRefiner`（以鼻底至下颏构建头部滚转感知木偶纹矩形门控，并抑制鬓发/碎发重叠），将编辑严格限定于嘴角下方至下颌缘走廊，不误改面颊上方或口唇边缘。
- **背景策略与解耦门控**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，只在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 硬直通；现役部署版本从旧 4 级网络升级至 5 级 U-Net 并配备解耦残差/门控精修子头，结合门控死区校准、非活跃区 OHEM、高权重负样本、色度保真、高频边缘与零直流偏置约束，彻底消除旧基线纯色皮肤 `-1.01 u8` 压暗直流偏移。
- **样本选择**：重点覆盖嘴角向两侧下巴延伸的木偶纹、口角下垂折痕与侧光下颌阴影正样本，按人物/原图分组混入充足光滑口角下颌负样本（`target == input`）及纯色平滑皮肤负样本；目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/mow/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（紧密面部对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=面部皮肤支持区（skin_face_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的光滑下颌与口角负样本（`target == input`），以验收误修率与纯色皮肤零直流偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/mow/pairs/v1-custom \
  --feature mow --mask-kind skin_face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature mow --run-name mow-v3-custom \
  --sources data/models/mow/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind skin_face_seg \
  --epochs 28 --steps-per-epoch 300 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/mow.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `6.44e-6`；INT8 vs FP32 `PSNR = 101.28 dB`、`max_diff = 0.2432 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0002 u8`；最大局部伪影 `5.3084 u8` | 零直流偏置通过（旧基线直流偏置 `1.0141 u8`） |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 56.57%`、`whole_drop = -55.65%`、`mag_ratio = 0.999`、`cos = 0.9049`、`hf_ratio = 0.921` | 较旧基线 `act_drop = 37.53%`、`whole_drop = -603.85%`、`mag_ratio = 0.617`、`cos = 0.6943` 显著提升；非活跃误改 `inact3 = 1.61%`，负例误改 `neg_px3 = 0.3244%`（负例中位最大误差 `11.26 u8`） |
| 真实多角度人像复核（`14` 正 / `8` 负） | 正例方向余弦 `0.9147`（旧 `0.6058`）、残差幅值比 `0.886`（旧 `0.528`）、高频比 `0.967`；负例误改 `0.0834%` | 真实负例中位最大误差 `6.31 u8`（旧 `5.83 u8`），兼顾清晰木偶纹淡化与自然肤质保留 |
| 推理延迟（CUDA） | `4.82 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
