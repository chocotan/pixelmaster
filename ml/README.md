# PixelMaster ML — 43 模型完整训练文档、脚本与源码指南

本目录包含 PixelMaster 全部 **43 个本地 AI 模型**（2 个高精度语义解析模型 + 41 个部位精修模型）的**完整训练源码、数据下载与预处理脚本、开源教师管线、可视化对比评估脚本，以及逐模型的独立训练手册（`ml/models/<model_id>/README.md`）**。

---

## 一、端到端四步训练流程

每个模型目录（`ml/models/<model_id>/README.md`）都严格包含以下 4 个可执行章节：

1. **数据集下载与命名规范**：使用 [`scripts/download_datasets.py`](scripts/download_datasets.py) 查询公开数据集来源、本地存放路径（统一位于 `ml/data/shared/<dataset>/`）及命名规范。
2. **数据预处理（ROI 裁剪、背景策略与掩码生成）**：使用 [`scripts/preprocess_retouch_dataset.py`](scripts/preprocess_retouch_dataset.py) / [`scripts/prepare_face_parsing_22.py`](scripts/prepare_face_parsing_22.py) 自动生成与 Rust 生产管线一致的输入切片与语义掩码。
3. **教师模型 / 目标真值准备**：
   - **开源教师 / 算法模型**（`face_parsing_segnext22`、`body_parsing_convnext29`、`body_hlsmooth`）：直接提供完整开源蒸馏/算法生成脚本与公开标注说明；
   - **成对精修任务**（其余 40 个局部精修模型）：不提供闭源教师，统一约定 `inputs/`、`targets/`、`masks/` 文件名对齐契约，并用 [`scripts/build_pair_manifest.py`](scripts/build_pair_manifest.py) 校验构建 `manifest.json`。
   - **纯开源 ComfyUI 合成成对图训练方案（推荐补充/零闭源依赖）**：也可以使用开源 **ComfyUI** 搭建两阶段成对数据生成工作流——**第一步**用文生图模型（如 Z-Image Turbo / FLUX / SDXL）批量生成带明确目标症状的高清人像原图（如重度双下巴、强油光、明显黑眼圈/眼袋、干裂唇纹、眼部红血丝、银发等）；**第二步**在 ComfyUI 中固定随机种子与构图，用图像编辑 / 局部重绘工作流（如 FLUX Kontext、Qwen-Image-Edit 或配合 `face_parsing_segnext22` 掩码的局部 Inpaint）对同一张原图生成**“已精修干净”的目标图**（保持五官身份、背景与光照严格一致，仅消除目标症状）。随后将原图与 ComfyUI 精修图分别放入 `inputs/<id>.png` 与 `targets/<id>.png`，运行 `preprocess_retouch_dataset.py`（提取一致 ROI 与掩码）和 `build_pair_manifest.py`，即可直接喂给 `train_retouch_v2.py` 训练或与公开真实人像数据集按权重混合训练！
4. **训练、ONNX 导出与对比图评估**：使用 [`train/train_retouch_v2.py`](train/train_retouch_v2.py) / [`train/train_body_parsing.py`](train/train_body_parsing.py) / [`train/train_face_parsing.py`](train/train_face_parsing.py) 启动训练并导出 ONNX，再用 [`scripts/eval_compare_grid.py`](scripts/eval_compare_grid.py) 生成 **`原图 | Teacher/目标 | Student | Teacher Δ×N | Student Δ×N`** 对比图及量化指标。

---

## 二、核心源码与脚本索引

| 路径 | 用途 |
|---|---|
| [`train/train_retouch_v2.py`](train/train_retouch_v2.py) | 统一 3/4 通道局部精修训练器（`RetouchUNetV2`：SE 注意力 + 多尺度空洞瓶颈 + 4/5 级下采样 + EMA + 掩码零泄露硬隔离 + ONNX 导出） |
| [`train/train_masked_feature.py`](train/train_masked_feature.py) | 轻量 4 通道 `MaskedFaceUNet` / `MaskedBodyUNet` 训练器 |
| [`train/masked_body_unet.py`](train/masked_body_unet.py) | 4 通道隔离残差 U-Net 骨架 |
| [`train/unet.py`](train/unet.py) | 3 通道轻量全卷积残差 U-Net 骨架 |
| [`train/train_face_parsing.py`](train/train_face_parsing.py) | 22 类面部语义解析（SegNeXt / MSCAN）独立训练与 ONNX 导出源码 |
| [`train/train_body_parsing.py`](train/train_body_parsing.py) | 29 类人体语义解析 v2（ConvNeXt-Small + Global Self-Attention FPN）训练与 ONNX 导出源码 |
| [`scripts/download_datasets.py`](scripts/download_datasets.py) | 公开数据集目录清单、下载引导与本地完整性核验 |
| [`scripts/preprocess_retouch_dataset.py`](scripts/preprocess_retouch_dataset.py) | 生产级 9 种 ROI 预设（头部/头颈/双下巴/眼部/头发/身体/肩腋/手部/服装）与 11 种语义掩码预处理脚本 |
| [`scripts/prepare_face_parsing_22.py`](scripts/prepare_face_parsing_22.py) | CelebAMask-HQ 22 类面部解析标签构建脚本（含巩膜/虹膜/牙齿细分） |
| [`scripts/distill_body_parsing_sapiens.py`](scripts/distill_body_parsing_sapiens.py) | 开源双教师（Meta Sapiens2-1B-Seg + BiRefNet-Portrait）人体解析高清蒸馏脚本 |
| [`scripts/gen_body_hlsmooth_teacher.py`](scripts/gen_body_hlsmooth_teacher.py) | `body_hlsmooth` 开源保边双边滤波高低频分离算法教师脚本 |
| [`scripts/build_pair_manifest.py`](scripts/build_pair_manifest.py) | 成对精修数据集校验、正负样本统计与 `manifest.json` 构建脚本 |
| [`scripts/eval_compare_grid.py`](scripts/eval_compare_grid.py) | 通用对比图（原图 / Teacher / Student / Delta×N）与量化指标（`Cos`, `r`, `ActiveMAE`, `ZeroMaskLeak`, `fg_iou`）生成脚本 |
| [`tools/ort_smoke.py`](tools/ort_smoke.py) | ONNX Runtime 推理冒烟测试脚本 |

---

## 三、43 个独立模型训练目录索引

### 1. 语义解析模型（2 个，全开源教师/标注）

| 模型 ID | 中文名称 | 输入 → 输出 | 训练手册 |
|---|---|---|---|
| `face_parsing_segnext22` | 22 类面部语义解析 | `[1,3,512,512]` → `[1,22,512,512]` | [`models/face_parsing_segnext22/README.md`](models/face_parsing_segnext22/README.md) |
| `body_parsing_convnext29` | 29 类人体语义解析 v2 | `[1,3,1024,768]` → `[1,29,256,192]` | [`models/body_parsing_convnext29/README.md`](models/body_parsing_convnext29/README.md) |

### 2. 面部、肤质、眼部与轮廓精修（22 个）

| 模型 ID | 中文名称 | 通道 / 分辨率 | ROI / 掩码 | 训练手册 |
|---|---|---|---|---|
| `blemish` | 面部祛痘祛斑 | 3ch / 512 | `face_head` / `none` | [`models/blemish/README.md`](models/blemish/README.md) |
| `textured` | 质感磨皮 | 3ch / 512 | `face_head` / `none` | [`models/textured/README.md`](models/textured/README.md) |
| `neutral_gray` | 中性灰磨皮 | 3ch / 512 | `face_head` / `none` | [`models/neutral_gray/README.md`](models/neutral_gray/README.md) |
| `face_skin_unify` | 面部肤色统一 | 3ch / 512 | `face_head` / `none` | [`models/face_skin_unify/README.md`](models/face_skin_unify/README.md) |
| `eye_hxs` | 眼部去红血丝 | 3ch / 256 | `eye_roi` / `none` | [`models/eye_hxs/README.md`](models/eye_hxs/README.md) |
| `quzhi` | 去痣 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/quzhi/README.md`](models/quzhi/README.md) |
| `qyg` | 面部去油光 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/qyg/README.md`](models/qyg/README.md) |
| `flw` | 去法令纹 (5-Stage) | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/flw/README.md`](models/flw/README.md) |
| `ttw` | 去抬头纹 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/ttw/README.md`](models/ttw/README.md) |
| `czw` | 去川字纹 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/czw/README.md`](models/czw/README.md) |
| `yzw` | 去眼皱纹 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/yzw/README.md`](models/yzw/README.md) |
| `hyq` | 去黑眼圈 (5-Stage) | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/hyq/README.md`](models/hyq/README.md) |
| `qyd` | 去眼袋 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/qyd/README.md`](models/qyd/README.md) |
| `qwc` | 去卧蚕 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/qwc/README.md`](models/qwc/README.md) |
| `cw` | 去唇纹 | 4ch / 512 | `face_head` / `face_seg` | [`models/cw/README.md`](models/cw/README.md) |
| `mow` | 去木偶纹 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/mow/README.md`](models/mow/README.md) |
| `qhq` | 去嘴角黑气 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/qhq/README.md`](models/qhq/README.md) |
| `qhz` | 去胡渣 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/qhz/README.md`](models/qhz/README.md) |
| `wg` | 面部五官微修 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/wg/README.md`](models/wg/README.md) |
| `lk` | 面部轮廓柔化 | 4ch / 512 | `face_head` / `skin_face_seg` | [`models/lk/README.md`](models/lk/README.md) |
| `jw` | 去颈纹 | 4ch / 512 | `head_neck` / `skin_full_seg` | [`models/jw/README.md`](models/jw/README.md) |
| `sxb` | 去双下巴 | 4ch / 512 | `sxb_tight` / `skin_full_seg` | [`models/sxb/README.md`](models/sxb/README.md) |

### 3. 牙齿精修（2 个）

| 模型 ID | 中文名称 | 通道 / 分辨率 | ROI / 掩码 | 训练手册 |
|---|---|---|---|---|
| `ycxc` | 牙齿祛瑕疵 | 4ch / 512 | `face_head` / `teeth_seg_dil11` | [`models/ycxc/README.md`](models/ycxc/README.md) |
| `ycby` | 牙齿边缘补齐 | 4ch / 512 | `face_head` / `teeth_seg_dil11` | [`models/ycby/README.md`](models/ycby/README.md) |

> 注：牙齿美白 / 明度 / 祛黄由 PixelMaster 原生 `face_parsing_segnext22` 牙齿掩码 + 色彩管线实时完成，无需单独神经网络。

### 4. 头发精修（8 个）

| 模型 ID | 中文名称 | 通道 / 分辨率 | ROI / 掩码 | 训练手册 |
|---|---|---|---|---|
| `hair_smooth` | 头发柔顺 | 4ch / 512 | `hair_head` / `hair_seg` | [`models/hair_smooth/README.md`](models/hair_smooth/README.md) |
| `hair_gloss` | 头发光泽 | 4ch / 512 | `hair_head` / `hair_seg` | [`models/hair_gloss/README.md`](models/hair_gloss/README.md) |
| `hair_gray` | 白发变黑 | 4ch / 512 | `hair_head` / `hair_seg` | [`models/hair_gray/README.md`](models/hair_gray/README.md) |
| `hair_part` | 填补发缝 | 4ch / 512 | `hair_head` / `hair_dil9` | [`models/hair_part/README.md`](models/hair_part/README.md) |
| `hair_strand` | 蓬松发丝 | 4ch / 512 | `hair_head` / `hair_dil15` | [`models/hair_strand/README.md`](models/hair_strand/README.md) |
| `hair_col_pos` | 发色提亮 | 4ch / 512 | `hair_head` / `hair_seg` | [`models/hair_col_pos/README.md`](models/hair_col_pos/README.md) |
| `hair_col_neg` | 发色压暗 | 4ch / 512 | `hair_head` / `hair_seg` | [`models/hair_col_neg/README.md`](models/hair_col_neg/README.md) |
| `qsf` | 去碎发 | 4ch / 512 | `hair_head` / `hair_halo` | [`models/qsf/README.md`](models/qsf/README.md) |

### 5. 身体、手部与服装精修（9 个）

| 模型 ID | 中文名称 | 通道 / 分辨率 | ROI / 掩码 | 训练手册 |
|---|---|---|---|---|
| `body_hlsmooth` | 身体高低频磨皮（开源算法教师） | 4ch / 512 | `body_skin` / `body_only_seg` | [`models/body_hlsmooth/README.md`](models/body_hlsmooth/README.md) |
| `body_neutral_gray` | 身体中性灰 | 4ch / 512 | `body_skin` / `body_only_seg` | [`models/body_neutral_gray/README.md`](models/body_neutral_gray/README.md) |
| `body_blemish` | 身体去瑕疵 | 4ch / 512 | `body_skin` / `body_only_seg` | [`models/body_blemish/README.md`](models/body_blemish/README.md) |
| `body_blemish_deep` | 身体深度去瑕疵 | 4ch / 512 | `body_skin` / `body_only_seg` | [`models/body_blemish_deep/README.md`](models/body_blemish_deep/README.md) |
| `furu` | 去副乳 | 4ch / 256 | `armpit_roi` / `skin_full_seg` | [`models/furu/README.md`](models/furu/README.md) |
| `hand_veins` | 手部去青筋 | 4ch / 512 | `hand_roi` / `skin_full_seg` | [`models/hand_veins/README.md`](models/hand_veins/README.md) |
| `hand_neutral` | 手部中性灰 | 4ch / 512 | `hand_roi` / `skin_full_seg` | [`models/hand_neutral/README.md`](models/hand_neutral/README.md) |
| `clothes_coarse` | 服装去大褶皱 | 4ch / 512 | `clothes_roi` / `cloth_seg` | [`models/clothes_coarse/README.md`](models/clothes_coarse/README.md) |
| `clothes_detail` | 服装精细除皱 | 4ch / 512 | `clothes_roi` / `cloth_seg` | [`models/clothes_detail/README.md`](models/clothes_detail/README.md) |

---

## 四、环境安装与快速验证

```bash
# 1. 安装 ML 依赖
pip install -e ml/

# 2. 下载运行与预处理所需的开源基础模型
python3 scripts/download-models.py --required-only

# 3. 核验本地公开数据集目录
python3 ml/scripts/download_datasets.py --verify
```
