# `tattoo_remove` — AI 祛纹身 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `tattoo_remove` |
| 中文功能 | AI 祛纹身（身体可见皮肤上的纹身墨迹去除与自然肤质重建，严格保护衣物、袖口、饰品、阴影及无纹身干净皮肤） |
| 所属类别 | 身体与手部 |
| 通用训练架构 | 5 级 4 通道门控残差 U-Net（`GatedRetouchUNetV2` / `RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本配备解耦残差/门控精修子头与门控死区校准）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,844,616` 字节（约 `8.84 MB`，SHA-256 `5632befe4e3f…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `body_medium_tile_rois()` + `Sem::BodySkin` + `MaskMode::BodySkinFillInkHoles`（对应训练掩码 `body_only_seg`）+ `MaskSupportOnly`（多 ROI 归一化与边界羽化，`gain = 1.00`，`non_face_geom = true`），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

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

## 2. 预处理：中等尺度身体分块、`BodySkinFillInkHoles` 填洞掩码与高难负样本

- **ROI 约定 `body_medium_tile_rois()`**：针对每个人物槽的暴露身体皮肤（`BodySkin \ AllFace`）提取连通域并按尺度自适应构块——紧凑肢体保持 `1.35×` 紧致方形裁剪，超长宽比（`> 1.9`）区域一分为二，大面积躯干/长肢按单块源图上限 `min(0.42 × src_max, 1536 px)`、步长 `0.80×` 生成重叠无嵌套网格（自动去重并抑制大小块嵌套稀释，每人物槽上限 `10` 块，无有效连通域时安全回退至主体框）。各裁片与掩码使用同一变换并同步缩放至 `512×512`（`crop = 512`）。
- **掩码语义 `MaskMode::BodySkinFillInkHoles`（`body_only_seg`）**：深色或大面积实心纹身易在原始皮肤分割中形成内部空洞；运行时以 `BodySkin \ AllFace` 为基础，仅对被身体皮肤完全包围的内部非排除空洞执行连通域封闭填洞与轻度形态闭运算，确保整块纹身落入可编辑支持域。同时在掩码生成与合成门控阶段双向硬排除衣物（`Clothes`）、头发（`Hair`）、面部（`AllFace`）与背景，绝不向衣领、袖口或背景外扩；合成采用 `MaskSupportOnly` 端点支持语义并结合多块边界羽化，不对软掩码二次衰减。
- **背景策略与门控零直通**：保留自然 RGB 背景。四通道网络读取完整 RGB 上下文，仅在输出端对 `mask == 0` 像素执行 `torch.where(mask > 0, pred, rgb)` 精确直通（`zero_mask_max = 0.0`）；现役部署版本配备解耦残差/门控精修子头并启用门控死区校准、非活跃区 OHEM、高权重负样本、色度保真、高频边缘/拉普拉斯与零直流偏置约束，确保清除墨迹后肤色与毛孔纹理连贯自然，且保护区与干净皮肤零漂移。
- **高难负样本与数据配比**：正样本须覆盖线条、图腾、文字、彩墨及大面积深色实心纹身（手臂、肩背、锁骨下、小腿等部位），并按人物/原图分组混入充足**高难负样本**（`target == input`）——包括无纹身干净身体皮肤、深浅色衣领与袖口边缘、手腕表带/饰品、以及强侧光/肢体投射阴影，辅以纯色皮肤负样本，防止模型将阴影、袖口或正常体毛纹理误擦。目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、掩码填洞边界、色彩空间与高难负样本后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/tattoo_remove/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（身体皮肤对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整祛纹身强度
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=填洞后身体皮肤支持区（body_only_seg）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留充足无纹身干净皮肤、袖口边界与强阴影高难负样本（`target == input`），以验收误修率与纯色皮肤零偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/tattoo_remove/pairs/v1-custom \
  --feature tattoo_remove --mask-kind body_only_seg --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature tattoo_remove --run-name tattoo_remove-v3-custom \
  --sources data/models/tattoo_remove/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind body_only_seg \
  --epochs 20 --steps-per-epoch 240 --batch 16 --lr 3.8e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘/拉普拉斯与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/tattoo_remove.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `5.96e-8`；INT8 vs FP32 `PSNR = 120.0 dB`、`max_diff = 0.0508 u8` | 54 个 INT8 权重张量，全零掩码误差 `0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.0 u8` | 旧基线直流偏置 `0.0488 u8`、最大伪影 `2.4428 u8` |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 76.31%`、`whole_drop = 74.11%`、`mag_ratio = 0.954`、`cos = 0.9483`、`hf_ratio = 0.696` | 离线回归 `7/7` 门槛全通过；较旧基线 `act_drop = 48.55%`、`mag_ratio = 0.564`、`cos = 0.7680` 大幅提升；非活跃误改 `inact3 = 0.71%`（旧 `1.30%`），负例误改 `neg_px3 = 0.0052%`（旧 `0.6848%`，负例中位最大误差 `0.0 u8`，旧 `47.06 u8`） |
| 真实多角度人像复核（`32` 干净露肤负例） | 负例误改 `0.0419%`（旧 `0.4263%`）、中位最大误差 `0.82 u8`（旧 `60.94 u8`） | 大幅消除旧版在干净手臂、袖口与阴影处的误擦伪影 |
| 推理延迟（CUDA） | `4.83 ms` | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]`，预热 `5` 次、采样 `25` 次均值 |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
