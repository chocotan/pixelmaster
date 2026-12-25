# `hair_col_neg` — 发色统一（负向，参考发尾）模型训练指南

## v6 系数模型（实验中，未部署）

发尾可比发根亮或暗，也可能只有色相差。自备配对数据要保留原始正负变化，按原图和拍摄组隔离训练与验证集。自然低变化样本保留原目标。禁用合成恒等负例、单向亮度限制和色度归零。

- 逐人取发区外接框和脸框并集，用并集宽度的 20% 向四边扩展并截边。保留原背景，线性缩放至 512×512。RGB 和软发区字节统一按 `(x−127.5)/127.5` 编入 `t258 [1,4,512,512]`。
- 每个 ID 同步保存 `input/`、`target/`、`masks/` 无损 PNG、`teacher_delta/` RGB16 PNG 和 `fields/` float32 NPY。差值编码为 `round_even((target−input+255)×128.5)`。直接监督的 `fields` 为 `[14,256,256]`，按行主序矩阵 9、矩阵权重 1、偏移 3、偏移权重 1 拼接，全部为有符号浮点数。只用合法自备的监督数据。
- 5 级编码器由 256 下采样至 16，GroupNorm 汇集全图统计，解码器跳接保留局部边界。网络共 3,027,790 参数。导出固定 `fields [1,14,256,256]`，每人 917,504 个值，量化缓存为 896 KiB。四组分别计算平均 L1 再等权求均值，联合逐像素 RGB 重建损失。量化、线性缩放和截断用真实字节前向与直通梯度。
- 先将每个系数映射成 `round_even((f+1)×127.5)` 的 u8 缓存，再线性放至实际 ROI。原始发区先在 512 网格做 41×41 椭圆膨胀和 49×49 盒滤，得到独立软支持 H。用当前原像素解算矩阵和偏移。强度只在最终截断前乘一次。全零输入掩码的直通在 RGB 合成后检查。另行检查语义误伤和弱参考。

v6 需要独立的系数解码和原分辨率合成。旧版 RGB 端点不能直接加载该图。下文均为历史 RGB 训练和部署记录，不能用于判定 v6 通过。

## 旧版 RGB 端点

| 属性 | 说明 |
|---|---|
| 模型标识 | `hair_col_neg` |
| 中文功能 | 发色统一（-，提亮暗部断层与深色阴影以统一发色） |
| 所属类别 | 头发精修 |
| 通用训练架构 | 5 级 4 通道残差 U-Net（`RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本配备解耦残差/门控精修子头与连续稀疏编辑门控）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,843,733` 字节（约 `8.84 MB`，SHA-256 `0c5e823990a3…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时完整头发 ROI（`hairs`）+ `hair_seg`（`MaskMode::Standard`）+ `StandardLinear`，定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **PPR10K (10K)** | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/source/` | `<group>_<index>.tif` 或 `<id>.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：完整头发 ROI、掩码与网络约束

- **ROI 约定 `hairs`（完整头发方形裁剪）**：基于人物头发语义边界框外扩 `1.35×`（形变激活时 `1.45×`）并投影为方形 ROI，覆盖全头发冠、中段与发尾的完整亮度与色相分布。输入、目标与掩码使用同一裁剪变换，全视野同步缩放至 `512×512`（`crop = 512`），使 5 级 U-Net 获取全局基准发色。
- **背景策略与解耦门控**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，只在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 硬直通；现役部署版本在 5 级 U-Net 末端采用解耦残差/门控精修子头并保留连续稀疏门控，配合色度保真、高频边缘保持、非活跃区 OHEM、高权重负样本与零直流偏置约束，自然提亮暗沉发区与深色阴影断层而不引发均匀发色整体漂移或泛灰。
- **样本选择**：与 `hair_col_pos` 共享完整头发输入与 `hair_seg` 掩码约定；在双向发色统一调节中，`hair_col_neg` 对应负向端（暗调统一与阴影提亮，`mean ΔY > 0`），而 `hair_col_pos` 对应正向端（压暗过曝亮带与浅色断层）。按人物/原图分组混入发色均匀负样本（`target == input`）及纯色平滑负样本；目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间与边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/hair_col_neg/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（完整头发裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整暗调发色统一强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=可编辑头发支持区（hair_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的均匀发色负样本（`target == input`），以验收误修与直流偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/hair_col_neg/pairs/v1-custom \
  --feature hair_col_neg --mask-kind hair_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature hair_col_neg --run-name hair_col_neg-v4-custom \
  --sources data/models/hair_col_neg/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind hair_seg \
  --epochs 26 --steps-per-epoch 360 --batch 10 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、色度保真、高频边缘与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/hair_col_neg.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `5.96e-8`；INT8 vs FP32 `PSNR = 120.0 dB`、`max_diff = 0.0007 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.0188 u8` | 旧基线直流偏置 `1.0980 u8`、最大伪影 `3.6440 u8` |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 53.08%`、`whole_drop = 49.60%`、`mag_ratio = 0.819`、`cos = 0.8933`、`hf_ratio = 1.011` | 较旧基线 `cos = 0.8389` 显著提升；非活跃误改 `inact3 = 0.27%`（旧 `0.44%`），负例误改 `neg_px3 = 0.6359%`（旧 `3.1896%`，负例中位最大误差 `0.05 u8`，旧 `7.87 u8`） |
| 真实多角度人像复核（`14` 正 / `2` 负） | 正例方向余弦 `0.7628`、高频比 `1.014`；负例中位最大误差 `5.76 u8`（旧 `13.47 u8`） | 真实负例误改占比 `2.85%`（旧 `5.38%`），保持完整发丝锐度 |
| 推理延迟（CUDA） | `4.84 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
