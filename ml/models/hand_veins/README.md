# `hand_veins` — 手部去青筋 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `hand_veins` |
| 中文功能 | 手部去青筋（手背与前臂凸起静脉及肌腱硬阴影自然柔化，保留指节结构、真实肤质纹理与袖口饰品边界） |
| 所属类别 | 身体与手部 |
| 通用训练架构 | 5 级 4 通道门控残差 U-Net（`GatedRetouchUNetV2` / `RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本采用 RGB 主干特征提取 `--rgb-backbone`、解耦残差/门控精修子头与连续稀疏编辑门控）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,331` 字节（约 `8.84 MB`，SHA-256 `33991edddeba…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `hand_rois()`（`hand_rois_for_slot()`）+ `Sem::BodySkin` + `MaskMode::Standard`（对应训练掩码 `body_only_seg`）+ `StandardLinear`（启用 `.native_hd_roi()` 高清 ROI、多 ROI 归一化与边界羽化，`gain = 1.00`，`non_face_geom = true`），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：腕部姿态 ROI、高清管线、`--rgb-backbone` 与真实/3D 隆起静脉配对

- **ROI 约定 `hand_rois()` + `.native_hd_roi()`**：基于 COCO 腕肘姿态关键点（左 `elbow=7, wrist=9`、右 `elbow=8, wrist=10`，腕点置信度 `≥ 0.35`）为左右手分别生成方形手背/前臂 ROI——肘点有效（置信度 `≥ 0.25`、前臂长 `≥ 16 px`）时以 `wrist + 0.20 × (wrist - elbow)` 为中心、半径 `max(0.78 × forearm, 48 px)`；无可用肘点时以腕点为中心、半径 `max(0.14 × min(W, H), 48 px)`；纯手部特写无骨架时安全回退至主体 `body.rect`，而检测到人体骨架但手腕被裁切或遮挡时不回退整身框，避免无关躯干被误处理。运行时启用 `.native_hd_roi()` 直接从原生高清源图取块并在高清空间合成，完整保留手背皮肤纹理、指节与饰品边缘。输入、目标与掩码使用同一变换同步缩放至 `512×512`（`crop = 512`）。
- **掩码语义 `Sem::BodySkin` + `MaskMode::Standard`（`body_only_seg`）**：覆盖手背、手指与前臂可见身体皮肤，排除衣物袖口、背景及面部保护区；合成启用多 ROI 归一化与边界羽化，确保双手交叠或靠近袖口时无缝过渡。
- **RGB 主干（`--rgb-backbone`）与门控零直通**：模型对外保持统一 `[N, 4, H, W]` 输入契约并在输出端对 `mask == 0` 执行 `torch.where(mask > 0, pred, rgb)` 精确直通（`zero_mask_max = 0.0`）；现役部署版本编码主干仅读取 3 通道 RGB 上下文（`--rgb-backbone`），避免指缝和手背边缘粗糙分割边界引入梯度伪影，末端使用解耦残差/门控精修子头并保持连续门控输出，配合高权重负样本、色度保真与零直流偏置约束，彻底消除旧基线纯色皮肤 `-1.72 u8` 压暗偏移与手背大片误改。
- **样本构建（同域真实配对 + 逼真 3D 隆起静脉配对 + 平滑手部高难负样本）**：除收集真实手背血管与肌腱明显的高清人像配对外，可结合同域手背原图构建逼真的 **3D 隆起明暗（ridge-shaded）手背静脉合成配对**（沿手背解剖走向模拟与环境主光一致的立体高光/投影坡度及自然肤色过渡，而非不自然的平面蓝线），以增强网络对显著静脉隆起与细微血管阴影的泛化能力；同时按人物/原图分组混入充足**平滑无青筋手部高难负样本**（`target == input`，含自然指节折痕、手腕饰品与袖口阴影）及纯色皮肤负样本。目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右手方向、色彩空间与负样本后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/hand_veins/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（手背/前臂对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整手部去青筋强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=手部身体皮肤支持区（body_only_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留充足平滑无青筋手部负样本（`target == input`），以验收误修率、指节纹理保持与纯色皮肤零偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/hand_veins/pairs/v1-custom \
  --feature hand_veins --mask-kind body_only_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature hand_veins --run-name hand_veins-v6-custom \
  --sources data/models/hand_veins/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind body_only_seg \
  --epochs 28 --steps-per-epoch 240 --batch 16 --lr 2.6e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘、色度保真与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/hand_veins.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `1.19e-7`；INT8 vs FP32 `PSNR = 112.90 dB`、`max_diff = 0.0059 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.0927 u8` | 旧基线直流偏置 `1.7238 u8`、最大伪影 `10.0905 u8` |
| 内部验证集（`31` 正 / `80` 负，按组零泄漏） | `act_drop = 32.01%`、`whole_drop = -4.88%`、`mag_ratio = 0.553`、`cos = 0.8426`、`hf_ratio = 1.003` | 较旧基线 `whole_drop = -113.03%`、`cos = 0.7831`、`inact3 = 18.72%` 大幅消除全局漂移与非活跃区误改（现 `inact3 = 2.35%`）；负例误改 `neg_px3 = 0.1607%`（旧 `5.4720%`，负例中位最大误差 `1.51 u8`，旧 `20.77 u8`） |
| 真实多角度人像复核（`7` 正 / `18` 负） | 正例方向余弦 `0.8201`（旧 `0.7306`）、高频比 `0.994`（旧 `0.977`）；真实负例误改 `0.3149%`（旧 `4.8628%`） | 真实负例中位最大误差由 `21.35 u8` 降至 `1.50 u8`，兼顾青筋柔化方向准确度与平滑手部近零误修 |
| 推理延迟（CUDA） | `4.69 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
