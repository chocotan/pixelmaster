# `qyd` — 去眼袋 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `qyd` |
| 中文功能 | 去眼袋（泪沟凹陷与膨出型眼袋阴影淡化，保留自然下睑卧蚕） |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | 5 级 4 通道残差 U-Net（`RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本采用 RGB 主干特征提取、解耦残差/门控精修子头与连续稀疏编辑门控）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 384`（`384×384`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,331` 字节（约 `8.84 MB`，SHA-256 `6cac822a24f7…`，详见 `config/model-manifest.json`） |
| ROI / 掩码与合成语义 | 运行时 `undereye_rois()`（单眼互不重叠 `384×384`）+ `Sem::FaceSkin`（对应训练掩码 `skin_face_seg`）+ `MaskSupportOnly` + `EyebagWocan`（`UnderEyeRefiner` 眼袋走廊门控与高清 `wocan_keep` 卧蚕保护，`gain = 1.00`，启用 `.native_hd_roi()` 高清 ROI 管线），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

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

## 2. 预处理：单眼 384 高清 ROI、卧蚕保护与解耦门控

- **ROI 约定 `undereye_rois()`**：基于 106 人脸关键点按双眼分别裁剪严格互不重叠的正方形单眼 ROI（以鼻梁中线沿头部主轴切分，确保左右眼框不相交；中心沿头部向下法向偏移 `0.22 × inter_eye`，边长 `max(1.00 × inter_eye, 2.20 × max(eye_w_l, eye_w_r))`；缺关键点时安全回退至头部框）。输入、目标与掩码使用同一裁剪变换并全视野同步缩放至 `384×384`（`crop = 384`），单眼有效分辨率约为整头 `512×512` 裁剪的 3 倍；运行时配合 `.native_hd_roi()` 直接从全分辨率源图取块并在高清空间合成，保留睫毛、卧蚕与细腻皮肤纹理。
- **掩码语义 `Sem::FaceSkin`（`skin_face_seg`）与高清卧蚕保护**：覆盖面部可见皮肤并严格排除眼裂、眼白、虹膜、眉毛与头发；运行时采用 `MaskSupportOnly` 端点支持语义与 `EyebagWocan` 策略，叠加 `UnderEyeRefiner` 眼袋解剖走廊门控（`eyebag_gate`，含鼻梁保护与眉下滚转安全带）及独立高清 `wocan_keep` 卧蚕保护权重，平滑眼袋与泪沟的同时完整留住下睑卧蚕形态，避免与 `qwc`（去卧蚕）混淆。
- **背景策略与 RGB 主干解耦门控**：保留自然 RGB 背景。四通道接口对外接收 `[N, 4, H, W]`，在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 硬直通；现役部署版本编码主干仅消费 RGB 上下文（避免刘海、睫毛或眼镜引起的掩码边界形状偏移），末端配备解耦残差/门控精修子头并联合非活跃区 OHEM、高权重负样本、防压暗约束、色度保真、高频边缘与零直流偏置约束，彻底消除旧基线纯色皮肤偏暗漂移。
- **样本选择**：重点覆盖膨出型眼袋、深泪沟阴影与多光照人像正样本，按人物/原图分组混入充足无眼袋干净眼周负样本（`target == input`）及纯色平滑皮肤负样本；目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/qyd/pairs/v1-custom/
├── input/<id>.png   # 384×384，8-bit RGB，无损 PNG（单眼无重叠对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整修改强度
├── masks/<id>.png   # 384×384，8-bit 灰度，0=保护，255=面部皮肤支持区（skin_face_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的干净眼周负样本（`target == input`），以验收误修率与纯色皮肤零偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/qyd/pairs/v1-custom \
  --feature qyd --mask-kind skin_face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature qyd --run-name qyd-eye384-custom \
  --sources data/models/qyd/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 384 --crop 384 --mask-kind skin_face_seg \
  --epochs 28 --steps-per-epoch 300 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`192/384/400`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/qyd.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `1.19e-7`；INT8 vs FP32 `PSNR = 119.75 dB`、`max_diff = 0.0100 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0001 u8`；最大伪影 `0.4400 u8` | 旧基线直流偏置 `0.8708 u8`、最大伪影 `4.2423 u8` |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 64.94%`、`whole_drop = 53.43%`、`mag_ratio = 0.918`、`cos = 0.9315`、`hf_ratio = 0.992` | 较旧基线 `act_drop = 3.13%`、`whole_drop = -85.13%`、`mag_ratio = 0.200`、`cos = 0.1338` 大幅提升；非活跃误改 `inact3 = 1.70%`，负例误改 `neg_px3 = 0.5939%`（旧 `1.7779%`，负例中位最大误差 `0.52 u8`，旧 `18.24 u8`） |
| 真实多角度人像复核（`23` 组眼部正例） | 方向余弦 `0.9369`（旧 `0.2531`）；残差幅值比 `0.896`（旧 `0.122`）；高频比 `0.966` | 单眼 `384×384` 高清 ROI 清晰保留睫毛、自然卧蚕与皮肤纹理 |
| 推理延迟（CUDA） | `3.29 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 384, 384]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
