# turing-retouch-sdk

**当前可评审成果：程度100的质感磨皮、面部中性灰、祛斑学生三项均已完成训练、留出验证与ONNX导出。** 程度在模型外混合，Python接口、制品、留出评估与限制见 [STUDENT_MODELS.md](docs/STUDENT_MODELS.md)。当前下载和首批状态见 [EXECUTION_STATUS.md](docs/EXECUTION_STATUS.md)。面部/身体肤色统一、遮背景身体中性灰、去红血丝、法令纹头部去背景及身体高低频的新批次真实进度见 [NEXT_FEATURES.md](docs/NEXT_FEATURES.md)，包含已完成、失败候选和仍在训练的区别。以下正文含早期探索记录，历史参数/计数/状态须以现行文档为准。

> **当前资格说明（2026-11-30）**：本文后续保留早期探索记录；其中祛瑕疵“直接减检测图”、分块等价、12项测试及旧训练PSNR改善的说法已撤回，不可作为正确性结论。最新修复、限制与版本化训练以 [PLAN.md](docs/PLAN.md) 和 [TRAINING_REVIEW.md](docs/TRAINING_REVIEW.md) 为准。AIInpaint静态恢复已证实必须先将洞内图像清零，再按图像/mask [0,1] 送入网络，不能用[-1,1]；原厂完整ROI/颜色匹配/通道颜色名称仍未知。数据按教师与程度版本隔离，当前为`data/pairs-v4-strength100`及独立10k版本；旧v2伪标签不混用。项目目标是开源实现图灵同类功能；提取权重可执行并不使其自动成为可公开分发的开源权重，学生模型也需单独记录数据和教师来源。

把 **图灵精修（Turing）** 的修图能力提取成可直接调用的 Python SDK / 命令行工具，用来批量处理开源人像数据集，生成「原图 → 修图后」训练对，供你训练自己的祛斑祛痘 / 中性灰磨皮 / 质感磨皮 / 均肤模型。

> 数据来源：`图灵精修.zip` 中 `SugoiNativeSDK.dll` 内嵌模型（原生 ONNX，上一轮已解出 47 个）与 `data.unity3d` 中 94 个 Unity Sentis 模型（本轮完成 **完整解码 + Sentis→ONNX 转换**）。魔镜（`magic_mirro.zip`）的 391 个 `.lib` 仍是 Fernet 加密、密钥未恢复，本 SDK **不包含**魔镜模型。

---

## 1. 快速开始

```bash
cd ml

# 单张：祛瑕疵 70 / 质感磨皮 60 / 中性灰 45（0..100，对应图灵滑杆）
./turing-retouch retouch --input portrait.jpg --output out.jpg --preset standard

# 自定义强度
./turing-retouch retouch --input portrait.jpg --output out.jpg \
    --blemish 60 --textured_smooth 50 --neutral_gray 30

# 批量处理整个文件夹（递归），并写 manifest
./turing-retouch batch --input dataset/raw --output dataset/retouched --glob '*.jpg' --recursive --preset natural

# 生成训练对：out/input/*.jpg（原图）+ out/target/*.jpg（图灵输出）+ manifest.json
./turing-retouch export-pairs --input dataset/before --out pairs/standard \
    --preset standard --glob '*' --max-side 1024 --save-masks --dataset faces-hq

# 一张图上对比多个预设
./turing-retouch grid --input portrait.jpg --output grid.jpg --presets none,natural,standard,strong
```

Python 调用：

```python
from turing_sdk import TuringRetoucher
from turing_sdk.retouch import Params
from turing_sdk.runtime import imread_rgb
import numpy as np

r = TuringRetoucher()                                   # 模型懒加载，首次调用约 0.5 s
img = imread_rgb('portrait.jpg').astype(np.float32) / 255.
out = r.process(img, Params(blemish=70, textured_smooth=60, neutral_gray=45))
mask = r.skin_mask(img, region='face')                  # HxWx1 软 mask
```

安装为包（可选）：`pip install -e .` 后可用 `turing-retouch` 命令；依赖 `numpy / opencv-python / onnxruntime / onnx`。有 CUDA 版 onnxruntime 时自动走 GPU。

---

## 2. 可用功能与对应模型

| 功能 | UI 名称 | `Params` 字段 | SDK 类型 | 模型 GUID / 文件 | 输出语义 |
|---|---|---|---|---|---|
| 中性灰（面部+身体共用） | 中性灰 | `neutral_gray` | 145 | `d2634182…` | 3ch，≈0.5 ± 残差 → dodge/burn 偏移 |
| 质感磨皮 | 质感磨皮 | `textured_smooth` | 135 | `34f39b90…` | 3ch 残差（保纹理高频压制） |
| 祛瑕疵（祛斑祛痘） | 祛瑕疵 | `blemish` | 100 | `24c318d3…` | 1ch 稀疏瑕疵图，从原图**减去** |
| 去瑕疵（残差式） | 去瑕疵 | `qxc` | 125 | `9c621f56…` | 3ch 残差 |
| 均肤 | 均肤 | `uniform_skin_tone` | 139 | `7f6cd4ed…` | 3ch 残差 |
| 手部中性灰 | 手部中性灰 | `hand_neutral_gray` | 114 | `6dccde77…` | 3ch 残差（无手部 mask，全图作用） |
| 皮肤 mask（面部） | — | `skin_mask(region='face')` | 24 | `b75675e8…` | 1ch 二值软 mask |
| 皮肤 mask（全身） | — | `skin_mask(region='full')` | 32 | `a1d2c60c…` | 1ch 二值软 mask |
| 皮肤分割（原生） | — | `skin_seg_native` | 302 | `emb_0x1ba6e60.onnx` | 608² RegSeg |

另外注册但未封装到 `Params` 的 DeepRetouch 网络（49 个，SDK 100–148）都可直接 `run_dynamic(rt, key, img)` 调用：`flw` 法令纹、`jw` 颈纹、`ttw` 抬头纹、`yzw` 眼周纹、`hyq` 黑眼圈、`lk` 泪沟、`qhq` 祛黑痣、`scar` 祛疤痕、`clothes_coarse/detail` 服装去皱、`smooth_hair` … 完整列表见 `./turing-retouch info` 或 [turing_sdk/models.py](turing_sdk/models.py)。

原生 ONNX 里还有可用于更完整祛斑流水线的组件（已注册，未封装）：`mole_box`（YOLO12n 痣检测 768²）、`mole_cls`（区域分类）、`lama_inpaint`（LaMa/FFC 修复，4ch→3ch）、`face_detector`（det_10g）、`body_detector`、`clothes_seg_native`、`bg_seg_native`。

---

## 3. 输出语义（重要）

DeepRetouch 这 49 个网络**不是直接输出修好的 RGB**，而是在真实人像上验证得到的两种约定：

```
3ch Sigmoid 输出，均值≈0.5，std≈0.001   →  残差/偏移图 r
   out = clip( in + (strength/100) · gain · (r − 0.5) · skin_mask )

1ch 输出，大部分为 0，仅在瑕疵处非零       →  稀疏瑕疵图 d
   out = clip( in − (strength/100) · blemish_gain · d · skin_mask )
```

`gain` 把模型 ~1e-3 的残差幅度放大到可见范围。残差里带有 ~1/255 的逐通道噪声，**色度噪声随 gain 线性放大**（实测 gain 10 → 1/255，gain 40 → 4/255，脸部会出现黄绿斑块），所以默认值（`gain_neutral_gray=15, gain_textured=20, blemish_gain=0.8`）是在 450×300 测试人像上调的：效果可见、色度噪声 ≲1.5/255。残差应用时还会按亮度/色度拆分（`lum_keep=1.0, chroma_keep=0.25`），因为中性灰/磨皮本质是亮度操作。**换数据集时先用 `grid` 看几档强度再定标**，`Params` 里全部可覆盖。

所有模型输入为 **RGB float32 NCHW，范围 [0,1]，无 mean/std 归一化**（已用原生 P01 与 Sentis 孪生模型逐值对比验证）。动态尺寸的 U-Net 要求 H、W 为 32 的倍数，SDK 自动 reflect padding 并在输出裁回；大于 `max_side`（默认 1600）先缩放推理再放回；`tile=512/768` 可走重叠分块推理（与整图结果差异 < 0.02）。

---

## 4. 数据集 → 训练对

```bash
# Faces-HQ（修图前文件夹作为输入）
./turing-retouch export-pairs --input Faces-HQ/修图前 --output pairs/faceshq_standard \
    --preset standard --glob '*' --max-side 1024 --save-masks --dataset faces-hq

# PPR10K / FiveK（16-bit TIFF 输入，SDK 以 8-bit sRGB 预览读取；可保留专家目标另做任务）
./turing-retouch export-pairs --input PPR10K/input --output pairs/ppr10k_natural \
    --preset natural --glob '*.tif' --max-side 1024 --dataset ppr10k

# CRHD-3K（无修图目标，图灵输出即目标）
./turing-retouch export-pairs --input CRHD-3K --output pairs/crhd_strong \
    --preset strong --glob '*.jpg' --recursive --max-side 1024 --dataset crhd3k
```

输出布局：

```
pairs/<name>/
  input/xxx.jpg      原图（可 --no-copy-input 只记路径）
  target/xxx.jpg     图灵输出（要蒸馏的目标）
  masks/xxx.png      皮肤 mask（--save-masks）
  manifest.json      预设参数、增益、文件列表、尺寸、数据集说明
```

训练建议：这是 image-to-image 蒸馏——用一个 U-Net/Pix2Pix 类网络学 `input → target`，loss 用 L1 + 可选的 LPIPS/SSIM；`masks/` 可作为注意力/损失加权，让网络重点学皮肤区域。若要分开学「祛斑」「磨皮」「中性灰」三个模型，分别用 `--preset blemish`、`--preset textured`、`--preset neutral_gray` 各导一套即可（互不干扰，manifest 里记录了各自的参数）。

预处理注意：PPR10K/FiveK 的输入是 16-bit TIFF，`imread_rgb` 会按 8-bit 读取（图灵模型本身就是 8-bit sRGB 工作流）；如果你要在 16-bit 上训练，请自己读取 TIFF 并把 SDK 的 `process()` 结果（[0,1] float）线性映射回 16-bit。

---

## 5. 本轮模型提取做了什么

1. **Sentis 完整解码**（`tools/decode_sentis_full.py`）。上一轮只解了每个 `.sentis` 的**前 512 字节**（XOR 密钥 `f32bbe29…`）。本轮发现每个文件**最后 512 字节也是加密的**，用另一把 16 字节密钥 `ad0ea1169e2d0e2864ccc6d829be2bf3`——这是之前所有模型「最后 1×1 卷积权重/偏置/Resize scales 是乱码」的原因。密钥用已知明文法恢复：原生 FP16 P01 皮肤分割器的末层权重就是明文，XOR 密文得到 16 字节周期流。94/94 文件解码后尾部 100% 为合理浮点。
2. **Sentis → ONNX 转换器**（`tools/sentis2onnx.py`）。解析 Program v4 FlatBuffer（chains / instructions / values / 常量缓冲区），按 Sentis `ModelLoader.cs` 的 kernel 参数布局重建 ONNX 图（Conv/Pad/Resize/AveragePool/Add/Split/Concat/ScaleBias/Resize 等 80+ kernel），int32 索引常量转 int64，Resize 未用输入留空，ReduceMean axes 走 opset 18 输入。94/94 通过 `onnx.checker` 与 onnxruntime。
3. **验证**：Sentis 版 P01（`9711f532…`）与原生 FP16 P01 在 608² 随机输入上 **max abs diff = 0.00000，corr = 0.999999**；全部 94 个模型 CPU 推理有限值、形状正确（`models/_ort_smoke.json`）；在真实人像上中性灰/质感磨皮/祛瑕疵/皮肤 mask 行为均合理（见上文语义）。

复现：

```bash
python3 tools/decode_sentis_full.py          # _re/.../combined_stream.bin → models/sentis/*.sentis
python3 tools/sentis2onnx.py models/sentis -o models/onnx
python3 tools/ort_smoke.py models/onnx models/_ort_smoke.json
python3 -m pytest tests/ -q                  # 12 项回归
```

---

## 6. 目录

```
turing_sdk/         SDK（models 注册表 / runtime ORT 封装 / retouch 算子 / datasets 训练对 / cli）
turing-retouch      shell 包装（等价 python3 -m turing_sdk.cli）
tools/              decode_sentis_full.py · sentis2onnx.py · ort_smoke.py
models/native/      原生 ONNX（8 个，来自 SugoiNativeSDK.dll）
models/onnx/        94 个转换后的 Sentis 模型（SDK 实际加载的目录）
models/sentis/      完整解码后的 .sentis 原文件 + _decode_manifest.json
tests/test_sdk.py   回归测试
_re/                逆向证据与报告（未改动）
```

---

## 7. 边界与限制（请务必读）

- **不是原软件逐像素复刻。** 模型权重是原厂的，但图灵原生 SDK 的完整流水线还包含裁剪/ROI、mask 构造、tile、shader 合成、强度→参数映射等未完全恢复的环节。本 SDK 的 `gain`、mask 羽化、执行顺序（祛瑕疵→磨皮→中性灰→均肤）是工程近似，不是从二进制逆向出来的。`body` 中性灰在 UI 里是 `2×zxh_body`，这里用同一 GUID 的同一强度。
- **手部中性灰没有手部 mask**（UI 用 `Hand_Neutral_Gray` 114 配合手部解析，我们只有 114 本身），当前全图作用，用前请自己裁手部 ROI。
- **祛斑祛痘只有 SDK 100/125 两张网络**；原生 DLL 里还有痣检测（YOLO12n）+ LaMa 修复链，已注册但未串成自动流水线（需要 ROI/mask 策略）。对明显大颗痘痘/痣，100 的稀疏图可能不够，后续可加 `mole_box → lama_inpaint`。
- **3 个 RegSeg 分割模型**（SDK 300/301/302）的 Sentis 版本末层 Resize scales 原生是运行时算的，导出器写的是占位符；转换器按原生对照填 `[1,1,4,4]`，SDK 中直接用原生 ONNX 版本。
- **PPR10K/FiveK 输入是 RAW/16-bit TIFF**，图灵模型是 8-bit sRGB 工作流，SDK 读取的是 8-bit 预览；用它们训练时注意色彩空间一致。
- **仅供研究**：模型权重来自商业软件，使用/分发请自行评估许可风险。
- 魔镜模型未包含（Fernet 密钥未恢复，见 `_re/win-decrypt/FINDINGS.md` 的 wine 路线）。

---

## 8. 已验证 / 未验证

| 项 | 状态 |
|---|---|
| 94 个 Sentis 完整解码（含尾 512B） | ✅ 94/94，尾部浮点 100% 合理 |
| Sentis→ONNX 转换 + checker + ORT 推理 | ✅ 94/94 |
| 与原生模型数值一致性 | ✅ P01 孪生 max diff 0 |
| 中性灰/质感磨皮/祛瑕疵/均肤/皮肤 mask 在人像上行为 | ✅ 合理，mask 正确排除眼睛/嘴/头发/衣服 |
| 强度单调、0 强度恒等、分块=整图、灰度/16bit/非 32 倍尺寸 | ✅ tests/test_sdk.py 12/12 |
| 与图灵原软件 UI 输出逐像素对照 | ❌ 未做（需要 Windows 原软件） |
| 大图（>4K）显存/耗时 | 仅测到 2400×1600（CPU ~3 s/张） |
| GPU（CUDA EP）路径 | 代码支持，本机 ORT 无 CUDA，未实测 |
