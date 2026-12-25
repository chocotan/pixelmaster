# `hair_strand` — 祛碎发-人物区域 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `hair_strand` |
| 中文功能 | 祛碎发-人物区域（清理落在面颊、颈部、身体皮肤与衣物表面的人物区内杂乱碎发，保留真实肤质、面料纹理与完整五官） |
| 所属类别 | 头发精修 |
| 通用训练架构 | 5 级 4 通道门控残差 U-Net（`GatedRetouchUNetV2` / `RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本配备解耦残差/门控精修子头与门控死区校准）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,733` 字节（约 `8.84 MB`，SHA-256 `6cdc1894f7f9…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `hair_halo_rois().0` + `Sem::Hair` + `MaskMode::HairPersonHalo` v2（对应训练掩码 `hair_halo` 人物内域变体）+ `StandardLinear`（启用 `.native_hd_roi()` 高清 ROI 与多块无缝归一合成，`gain = 1.00`，`FOOTPRINT_HAIR`），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：发缘分块、`HairPersonHalo` v2 人物内域掩码与高清管线

- **ROI 约定 `hair_halo_rois().0` + `.native_hd_roi()`**：与 `hair_flyaway` 共享头部与发缘外轮廓分块策略——主裁剪框以面部语义框构造 `1.45×` 头部方形框（中心上移框高 `5%`），发冠高于主框时按 `crown_pad = clamp(0.25 × max(fw, fh), 24, 200)` 向上扩展；对于长发或高清人像超出主框安全内域的落发轮廓，按不超过 `1280 px` 源图边长（步长 `0.68×`）自动补充重叠外轮廓分块（无可用轮廓块时回退至 `hairs`）。运行时启用 `.native_hd_roi()` 从全分辨率源图取块并执行多块无缝归一融合，保证贴肤/贴衣细发丝在高清分辨率下清晰可辨。各裁片与掩码同步缩放至 `512×512`（`crop = 512`）。
- **掩码语义 `MaskMode::HairPersonHalo` v2**：运行时由 `build_hair_person_halo_mask_v2` 构造人物内域碎发支持带（`strand_mask = hair_outer × whole_person × (1 - org_prot) × keep_other`）——在当前人物 `WholePerson` 内部**保留面部皮肤（`FaceSkin`）、颈部皮肤（`NeckSkin`）、身体皮肤（`BodySkin`）与衣物（`Clothes`）**的发缘外扩带（外扩半径 `halo_r = clamp(outer_r × 2/3, 12, 64)`），在 `WholePerson` 外部背景区域严格置零（背景外缘碎发由 `hair_flyaway` 独立处理）；同时严格扣除 8 通道面部五官保护集 `FACE_PROTECTION`（`Brows`、`Eyes`、`Lips`、`Teeth`、`Mouth`、`OralCavity`、`EyeWhite`、`Iris`，经膨胀平滑后乘以 `1.35` 截断）以及其他人物槽 `WholePerson`，防止误擦眉眼唇齿或误伤合影中其他人物。
- **背景策略与解耦门控**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，只在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 精确直通（`zero_mask_max = 0.0`）；现役部署版本配备解耦残差/门控精修子头并启用门控死区校准、非活跃区 OHEM、高权重负样本、色度保真、高频边缘/拉普拉斯与零直流偏置约束，彻底解决旧基线对皮肤和衣面大面积过平滑及纯色区高伪影问题。
- **样本选择**：重点涵盖落在额头、面颊、颈侧、肩胸皮肤以及深浅色衣物领口表面的人物区内杂乱碎发正样本，按人物/原图分组混入充足脸颈衣面整洁无碎发负样本（`target == input`）及纯色平滑负样本；目标在掩码零区及 `FACE_PROTECTION` 五官保护区必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、五官保护边界、色彩空间与负样本后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/hair_strand/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（发缘对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整人物区祛碎发强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=人物内域发缘支持区（HairPersonHalo v2）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的整洁人物表面负样本（`target == input`），以验收误修率、五官零泄露与皮肤纹理保持。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/hair_strand/pairs/v1-custom \
  --feature hair_strand --mask-kind hair_halo --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature hair_strand --run-name hair_strand-v5-custom \
  --sources data/models/hair_strand/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind hair_halo \
  --epochs 16 --steps-per-epoch 210 --batch 16 --lr 2.2e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘/拉普拉斯与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/hair_strand.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `1.19e-7`；INT8 vs FP32 `PSNR = 97.34 dB`、`max_diff = 0.0445 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.0197 u8` | 旧基线直流偏置 `0.0272 u8`、最大伪影 `17.8666 u8` |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 42.73%`、`whole_drop = -9.49%`、`mag_ratio = 0.594`、`cos = 0.8222`、`hf_ratio = 0.877` | 较旧基线 `act_drop = -17.05%`、`whole_drop = -296.13%`、`cos = 0.6606`、`hf_ratio = 0.602` 大幅净化；非活跃误改 `inact3 = 0.52%`（旧 `11.13%`），负例误改 `neg_px3 = 0.0140%`（旧 `1.2217%`，负例中位最大误差 `0.02 u8`，旧 `22.21 u8`） |
| 真实多角度人像复核（`14` 正例） | 正例方向余弦 `0.7914`（旧 `0.7488`）、高频比 `0.869`（旧 `0.660`）、残差幅值比 `0.566` | 在有效清理贴脸/贴衣碎发的同时保留皮肤与面料高频细节，消除旧版大面积糊脸涂抹 |
| 推理延迟（CUDA） | `4.98 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
