# `armpit_fold` — 去副乳 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `armpit_fold` |
| 中文功能 | 去副乳（肩腋部多余褶皱与副乳阴影平滑收整，严格保护衣物肩带、胸骨与上臂轮廓） |
| 所属类别 | 身体与手部 |
| 通用训练架构 | 5 级 4 通道残差 U-Net（`RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本由 `256×256` 升级至 `512×512` 原生分辨率，配备解耦残差/门控精修子头与门控死区校准）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`，已于 `registry.rs` 与 `preset.rs` 由 `256` 升级至 `512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,733` 字节（约 `8.84 MB`，SHA-256 `5f3ff4ba00cd…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `upper_body_rois()` / `armpit_rois_for_slot()` + `Sem::BodySkin` 扣除 `AllFace`（对应训练掩码 `body_only_seg`）+ `StandardLinear`（多 ROI 归一化与边缘羽化，`gain = 1.00`）+ `ArmpitFoldRefiner`（姿态解剖安全护栏），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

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

## 2. 预处理：512 肩腋姿态 ROI、身体皮肤掩码与 `ArmpitFoldRefiner` 护栏

- **ROI 约定 `upper_body_rois()` / `armpit_rois_for_slot()`**：基于人体姿态关键点（肩、肘、髋）计算姿态角不变的躯干参考尺度 `ref_scale` 与向下轴线；正面及微侧姿态按左右肩腋褶皱分别裁出独立方形 ROI（半径 `0.28 × ref_scale`），侧身姿态输出单侧中心肩腋 ROI（半径 `0.30 × ref_scale`），缺失骨架时安全回退至上半身框（主体高度上 55%）。输入、目标与掩码使用同一裁剪变换并同步缩放至 `512×512`（`crop = 512`），较旧版 `256×256` 提升 4 倍像素面积，完整保留腋下皮肤质感与肩带边缘。
- **掩码语义 `Sem::BodySkin \ AllFace`（`body_only_seg`）与 `ArmpitFoldRefiner`**：仅保留身体可见皮肤并严格排除面部、头发、衣物、肩带、饰物与背景；运行时在 `StandardLinear` 合成下启用多 ROI 归一化与边界羽化，并叠加 `ArmpitFoldRefiner` 三重姿态解剖护栏（屏蔽肩线以上锁骨与吊带区、屏蔽正面胸骨中线区、屏蔽横跨胸前的手臂/手腕/手掌遮挡），防止衣物位移与非腋部误改。
- **背景策略与解耦门控**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，只在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 硬直通；现役部署版本配备解耦残差/门控精修子头并启用门控死区校准、非活跃区 OHEM、高权重负样本、高频边缘与零直流偏置约束，确保有袖遮挡或干净无副乳样本几乎零误改。
- **样本选择**：通用数据集中露肩/吊带/无袖礼服样本占比偏低，建议重点筛选无袖正样本并按人物/原图分组混入充足着袖遮挡及无副乳干净肩腋负样本（`target == input`）；左右两侧裁片必须保留同一人物来源分组，目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/armpit_fold/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（肩腋局部对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=身体皮肤支持区（body_only_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的无副乳与着袖遮挡负样本（`target == input`），以验收零误修与衣缘保护。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/armpit_fold/pairs/v1-custom \
  --feature armpit_fold --mask-kind body_only_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature armpit_fold --run-name armpit_fold-v3-512-custom \
  --sources data/models/armpit_fold/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind body_only_seg \
  --epochs 28 --steps-per-epoch 300 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/armpit_fold.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `1.49e-7`；INT8 vs FP32 `PSNR = 120.0 dB`、`max_diff = 0.0005 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0071 u8`；最大伪影 `0.2513 u8` | 较旧 `256` 基线最大伪影 `0.4038 u8` 进一步收敛 |
| 内部验证集（`103` 正 / `80` 负，按组零泄漏） | `act_drop = 34.12%`、`whole_drop = 7.38%`、`mag_ratio = 0.727`、`cos = 0.7985`、`hf_ratio = 0.932` | 较旧 `256` 基线 `act_drop = 14.72%`、`mag_ratio = 0.408`、`cos = 0.4853` 显著提升；非活跃误改 `inact3 = 0.71%`，负例误改 `neg_px3 = 0.0660%`（旧 `0.1887%`，负例中位最大误差 `0.01 u8`，旧 `0.37 u8`） |
| 真实多角度人像复核（`6` 正 / `18` 负） | 正例方向余弦 `0.8350`（旧 `0.6383`）、残差幅值比 `0.892`（旧 `0.703`）、高频比 `0.963`（旧 `0.751`）；负例误改 `0.0195%`（旧 `9.9090%`） | 真实负例中位最大误差由 `22.07 u8` 降至 `0.01 u8`，彻底消除旧版肩腋误改与模糊 |
| 推理延迟（CUDA） | `4.71 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
