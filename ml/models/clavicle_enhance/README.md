# `clavicle_enhance` — 锁骨增强 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `clavicle_enhance` |
| 中文功能 | 锁骨增强（锁骨凹窝与骨脊自然立体光影塑形，严格保护衣物领口、颈部饰品与无露肤区域） |
| 所属类别 | 身体与手部 |
| 通用训练架构 | 5 级 4 通道门控残差 U-Net（`GatedRetouchUNetV2` / `RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本配备解耦残差/门控精修子头与门控死区校准）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,733` 字节（约 `8.84 MB`，SHA-256 `bf0a558b6a4e…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `clavicle_rois_v2()`（姿态肩点锚定方形 ROI + `≥ 2%` 露肤门槛）+ `Sem::BodySkin` + `MaskMode::Standard`（对应训练掩码 `body_only_seg`）+ `StandardLinear`（`gain = 1.00`，`FOOTPRINT_BODY`），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |
| **ATR Human Parsing** | https://github.com/lemondan/HumanParsing-Dataset | `ml/data/shared/atr/extracted/humanparsing/` | `JPEGImages/<id>.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：肩点锚定 `clavicle_rois_v2()`、露肤门槛与身体皮肤掩码

- **ROI 约定 `clavicle_rois_v2()`**：基于人体姿态关键点与露肤比例门控的专用锁骨方形裁剪——优先读取 COCO 左右肩关键点 `kps[5]` 与 `kps[6]`（置信度 `≥ 0.30`、有效肩距 `sh_d ≥ 40 px`），构造中心 `cx = 0.5 × (l.x + r.x)`、`cy = 0.5 × (l.y + r.y) + 0.08 × sh_d`、边长 `side = max(sh_d × 1.15, face_max × 2.0)` 的方形框并夹紧至源图边界；缺少有效肩点时回退至人脸语义框下缘参考方形框（`side = max(fw, fh) × 2.2`、`cy0 = max(fb - 0.15 × fh, 0)`）。随后执行暴露身体皮肤比例检查（`exposed_body_skin_fraction(slot, sq) ≥ 2%`，要求 `BodySkin > 100 && AllFace ≤ 100`），高领衣物或未露胸颈的样本直接跳过，零推理开销且严格零误改。有效裁片与掩码同步缩放至 `512×512`（`crop = 512`）。
- **掩码语义 `Sem::BodySkin` + `MaskMode::Standard`（`body_only_seg`）**：仅保留胸颈与肩部可见身体皮肤，严格排除面部、头发、衣领、吊带与背景；合成采用 `StandardLinear` 线性叠加，保持肩颈光影自然过渡。
- **背景策略与门控零直通**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，仅在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 精确直通（`zero_mask_max = 0.0`）；现役部署版本配备解耦残差/门控精修子头并启用门控死区校准、非活跃区 OHEM、高权重负样本、色度保真、高频边缘与零直流偏置约束，消除旧基线对无锁骨负例的假阴影误画与纯色皮肤压暗偏置。
- **样本选择**：重点覆盖露肩、V 领、方领、吊带、一字肩及不同光照方向下清晰或柔和锁骨的正样本，按人物/原图分组混入充足高领遮挡、光影平坦无需塑形、男性厚重胸颈或强领口阴影负样本（`target == input`）与纯色皮肤负样本；注意配戴项链/吊坠样本的局部避让，目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、肩点偏移、领口掩码边界、色彩空间与负样本后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/clavicle_enhance/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（肩点锚定锁骨对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整锁骨增强强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=胸颈身体皮肤支持区（body_only_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的高领遮挡与无须塑形负样本（`target == input`），以验收零误修、领口保护与纯色皮肤零偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/clavicle_enhance/pairs/v1-custom \
  --feature clavicle_enhance --mask-kind body_only_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature clavicle_enhance --run-name clavicle_enhance-v5-custom \
  --sources data/models/clavicle_enhance/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind body_only_seg \
  --epochs 16 --steps-per-epoch 210 --batch 16 --lr 2.5e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/clavicle_enhance.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `5.96e-8`；INT8 vs FP32 `PSNR = 115.93 dB`、`max_diff = 0.0182 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.0231 u8` | 旧基线直流偏置 `0.1864 u8`、最大伪影 `4.4389 u8` |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 36.50%`、`whole_drop = -13.71%`、`mag_ratio = 0.611`、`cos = 0.7100`、`hf_ratio = 1.023` | 较旧基线 `act_drop = 11.77%`、`whole_drop = -69.05%`、`cos = 0.5687` 显著提升；非活跃误改 `inact3 = 1.79%`（旧 `6.14%`），负例误改 `neg_px3 = 0.0%`（旧 `0.2598%`，负例最大误差 `0.50 u8`、中位最大误差 `0.0 u8`，旧 `11.02 u8`） |
| 真实多角度人像复核（`8` 正 / `8` 负） | 真实负例误改 `0.0%`（旧 `0.6349%`）、中位最大误差 `0.20 u8`（旧 `11.90 u8`）；正例方向余弦 `0.5743`（旧 `0.5661`）、高频比 `1.008` | 彻底消除旧版在无露锁骨与遮挡胸颈样本上的假阴影溢出 |
| 推理延迟（CUDA） | `4.97 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
