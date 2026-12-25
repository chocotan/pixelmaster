# `teeth_edge` — 牙齿边缘补齐 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `teeth_edge` |
| 中文功能 | 牙齿边缘补齐（齿缘轻微缺口、切端不齐与齿间缝隙边缘自然补齐，保留唇红与真实齿面质感） |
| 所属类别 | 牙齿精修 |
| 通用训练架构 | 5 级 4 通道残差 U-Net（`RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本配备解耦残差/门控精修子头与显式稀疏编辑门控）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,733` 字节（约 `8.84 MB`，SHA-256 `f29954b8a6bd…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `mouth_teeth_rois()`（`FOOTPRINT_MOUTH`）+ `Sem::Teeth` + `MaskMode::TeethDilated(10)`（对应训练掩码 `teeth_seg_dil21`）+ `StandardLinear`（`gain = 1.00`，启用 `.native_hd_roi()` 高清 ROI 管线），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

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

## 2. 预处理：紧致露齿 ROI、宽域膨胀掩码与高清管线

- **ROI 约定 `mouth_teeth_rois()` + `.native_hd_roi()`**：与 `teeth_blemish` 共享紧致露齿方形 ROI——在人物面框内扫描 `LocalToneSemantic::Teeth`（阈值 `> 100`），内置闭口守卫（代理像素 `< 12` 或有效宽高 `≤ 2×1` 时直接跳过，闭口帧零开销、严格零误改）；有效露齿样本以牙齿中心构造边长 `side = max(2.4 × bw, 3.8 × bh, 0.28 × face_span)`（形变激活时乘以 `1.08×`）的方形裁片并夹紧至源图边界，全视野同步缩放至 `512×512`（`crop = 512`）。同时启用 `.native_hd_roi()` 直接从原生高清源图取块并在高清空间合成，清晰还原补齐后的齿缘切端与釉质锐度。
- **掩码语义 `MaskMode::TeethDilated(10)`（`teeth_seg_dil21`）**：相较 `teeth_blemish` 的半径 `5` 膨胀，`teeth_edge` 对牙齿语义执行更宽的半径 `10` 像素（21×21 核）膨胀及半径 `4` 像素平滑，确保切端缺口外侧与齿缝边缘的补齐像素完全落入可编辑支持域，同时隔绝唇面与面部皮肤误改。
- **背景策略与高频锐度约束**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，只在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 硬直通；现役部署版本配备解耦残差/门控精修子头，联合非活跃区 OHEM、高权重负样本、色度保真、高频边缘/拉普拉斯锐度损失与零直流偏置约束，彻底消除旧基线纯色皮肤 `-1.49 u8` 压暗偏移与全图漂移。
- **样本选择**：重点筛选露齿且存在轻微牙缘缺口、切端参差或小牙缝的正样本，按人物/原图分组混入充足齿缘整齐露齿及闭口负样本（`target == input`）；目标与原图保持严格几何对齐，在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、口腔边界、色彩空间与负样本后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/teeth_edge/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（紧致露齿对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=宽域牙齿扩展支持区（teeth_seg_dil21）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的整齐齿缘与闭口负样本（`target == input`），以验收误修率、边缘自然度与纯色皮肤零偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/teeth_edge/pairs/v1-custom \
  --feature teeth_edge --mask-kind teeth_seg_dil21 --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature teeth_edge --run-name teeth_edge-v3-tight-custom \
  --sources data/models/teeth_edge/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind teeth_seg_dil21 \
  --epochs 28 --steps-per-epoch 300 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/teeth_edge.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `2.98e-7`；INT8 vs FP32 `PSNR = 120.0 dB`、`max_diff = 0.0331 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.1940 u8` | 旧基线直流偏置 `1.4862 u8`、最大伪影 `8.6382 u8` |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 42.47%`、`whole_drop = -11.76%`、`mag_ratio = 0.899`、`cos = 0.8254`、`hf_ratio = 0.900` | 较旧基线 `act_drop = 25.36%`、`whole_drop = -214.25%`、`mag_ratio = 0.522`、`cos = 0.6647` 显著提升；非活跃误改 `inact3 = 0.87%`（旧 `0.90%`），负例误改 `neg_px3 = 0.1244%`（负例中位最大误差 `5.74 u8`，旧 `6.12 u8`） |
| 真实多角度人像复核（`2` 正 / `4` 负） | 正例方向余弦 `0.7840`（旧 `0.1495`）、残差幅值比 `0.724`（旧 `0.256`）、高频比 `0.929`；负例误改 `0.0185%`（旧 `0.0221%`） | 宽域膨胀掩码与高清管线兼顾齿缘补齐幅值与真实负例近零误改（中位最大误差 `0.0 u8`） |
| 推理延迟（CUDA） | `4.66 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
